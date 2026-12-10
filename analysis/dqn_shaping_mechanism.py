"""Claim 3 'why': which part of DQN makes it get stuck on shaped DoorKey-6x6? Two targeted changes.

Shaped (c = 1) DQN ends up with inflated, nearly flat Q-values and repeats a do-nothing action
(analysis/dqn_shaping_trace.py). Two standard suspects, each switched off on its own:
  timeout_terminal  treat the 100-step time limit as an episode end, so a self-loop's value is grounded by
                    the end of the episode instead of being bootstrapped forever (SB3 replay buffer
                    handle_timeout_termination=False)
  double            Double DQN target (online network picks the next action, target network scores it),
                    the usual fix for Q-value over-estimation (van Hasselt et al. 2016)
  baseline          unchanged (as in the reruns)
Each: c = 1, epsilon decay over 500k steps, 600k steps, seeds 0-2. After training: greedy episodes (goal reached?)
and Q(start) vs the return actually obtained.

Usage (from the repo root): python analysis/dqn_shaping_mechanism.py --variant double --seed 0
                            > results/shaping_why/mechanism_double_seed0.txt
"""
import argparse
import os
import sys
from collections import Counter

import gymnasium as gym
import numpy as np
import stable_baselines3
import torch
import torch.nn.functional as F
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv
from torch import nn

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from dqn_shaping_trace import ENV, trace  # noqa: E402
from train_logged import ScaleShaping  # noqa: E402

DECAY = 500_000


class DoubleDQN(stable_baselines3.DQN):
    """SB3 DQN with the Double-DQN target; everything else unchanged."""

    def train(self, gradient_steps, batch_size=100):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []
        for _ in range(gradient_steps):
            data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            with torch.no_grad():
                next_a = self.q_net(data.next_observations).argmax(dim=1, keepdim=True)
                next_q = self.q_net_target(data.next_observations).gather(1, next_a)
                target = data.rewards + (1 - data.dones) * self.gamma * next_q
            q = self.q_net(data.observations).gather(1, data.actions.long())
            loss = F.smooth_l1_loss(q, target)
            losses.append(loss.item())
            self.policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self._n_updates += gradient_steps
        self.logger.record("train/loss", np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["baseline", "timeout_terminal", "double"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--c", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=600_000)
    a = ap.parse_args()
    import effective_horizon  # noqa: F401
    torch.set_num_threads(1)
    env = make_vec_env(lambda: ScaleShaping(gym.make(ENV), a.c), n_envs=1, seed=a.seed, vec_env_cls=DummyVecEnv)
    cls = DoubleDQN if a.variant == "double" else stable_baselines3.DQN
    kw = dict(replay_buffer_kwargs={"handle_timeout_termination": False}) if a.variant == "timeout_terminal" else {}
    model = cls("MlpPolicy", env, policy_kwargs={"features_extractor_kwargs": {}, "activation_fn": nn.ReLU},
                buffer_size=100_000, learning_rate=1e-4, batch_size=32, gamma=0.99, learning_starts=0,
                target_update_interval=1000, train_freq=4, gradient_steps=1, exploration_fraction=DECAY / a.steps,
                exploration_final_eps=0.01, seed=a.seed, **kw)
    model.learn(total_timesteps=a.steps)
    out = trace(model, a.c, eps=0.0, seed=a.seed)
    tot = Counter()
    for e in out:
        tot.update(e["events"])
    q0 = out[0]["q_first_steps"][0][2]
    print(f"variant={a.variant} c={a.c} seed={a.seed} steps={model.num_timesteps}")
    print(f"greedy totals over {len(out)} episodes: {dict(tot)}")
    print(f"goal reached in {tot.get('goal', 0)} of {len(out)} greedy episodes")
    print(f"Q(start) = {np.round(q0, 3).tolist()}  actual discounted return from start = "
          f"{out[0]['actual_discounted_return_first_steps'][0]}")
    print(f"first greedy episode actions: {out[0]['actions']}")


if __name__ == "__main__":
    main()
