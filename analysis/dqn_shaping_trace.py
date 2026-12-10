"""Claim 3 'why': trace what a DQN agent actually does on shaped DoorKey-6x6.

Hypothesis: the key bonus is paid only the first time the key is picked up (a hidden 'has been picked up' flag),
but the agent's observation does not show that flag. After dropping the key, the scene looks like a fresh key,
so DQN may learn to drop and re-pick the key forever, expecting a bonus that never comes, instead of going on to
the door and the goal. Tabular Q-learning sees the flag (it is part of the tabular state) and does not get stuck.

Trains DQN exactly as scripts/train_logged.py (same hyperparameters, epsilon decay over 500k steps) for --steps
steps, then runs greedy episodes and counts key pickups, key drops, door openings/closings and goals. For the
first episode it also prints the network's Q-values (actions: left, right, forward, pickup, drop, toggle) at the
first 5 steps next to the discounted return the agent actually gets from there, to show over-estimation.

Usage (from the repo root):
    python analysis/dqn_shaping_trace.py --c 1 --seed 0 --steps 600000 > results/shaping_why/trace_c1_seed0.txt
"""
import argparse
import json
import os
import sys
from collections import Counter

import gymnasium as gym
import numpy as np
import stable_baselines3
import torch
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from train_logged import ScaleShaping  # noqa: E402

ENV = "BRIDGE/MiniGrid-DoorKey-6x6-OpenDoorsPickupShaped-v0"
DECAY = 500_000  # same epsilon schedule as the 500k-decay rerun setting


def doors_open(u):
    return sum(1 for o in u.grid.grid if o is not None and o.type == "door" and o.is_open)


def trace(model, c, n_episodes=10, eps=0.0, seed=0):
    import effective_horizon  # noqa: F401
    env = ScaleShaping(gym.make(ENV), c)
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        u = env.unwrapped
        ev, acts, ret = Counter(), Counter(), 0.0
        qlog, rewards = [], []
        for t in range(100):
            carry_before, doors_before = u.carrying, doors_open(u)
            if rng.random() < eps:
                a = int(rng.integers(env.action_space.n))
            else:
                a = int(model.predict(obs, deterministic=True)[0])
            acts[u.actions(a).name] += 1
            if t < 5 and i == 0:
                with torch.no_grad():
                    q = model.q_net(torch.as_tensor(obs[None]).float()).numpy()[0]
                qlog.append((t, u.actions(a).name, np.round(q, 3).tolist()))
            obs, r, term, trunc, _ = env.step(a)
            rewards.append(r)
            ret += r
            if carry_before is None and u.carrying is not None:
                ev["key picked up"] += 1
            if carry_before is not None and u.carrying is None:
                ev["key dropped"] += 1
            d = doors_open(u) - doors_before
            if d > 0:
                ev["door opened"] += 1
            if d < 0:
                ev["door closed"] += 1
            if term:
                ev["goal"] += 1
                break
        disc = [sum(0.99 ** k * x for k, x in enumerate(rewards[j:])) for j in range(min(5, len(rewards)))]
        out.append(dict(episode=i, steps=t + 1, ret=round(ret, 3), events=dict(ev), actions=dict(acts),
                        q_first_steps=qlog, actual_discounted_return_first_steps=np.round(disc, 3).tolist()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=600_000)
    a = ap.parse_args()
    import effective_horizon  # noqa: F401
    torch.set_num_threads(1)
    env = make_vec_env(lambda: ScaleShaping(gym.make(ENV), a.c), n_envs=1, seed=a.seed, vec_env_cls=DummyVecEnv)
    model = stable_baselines3.DQN(
        "MlpPolicy", env, policy_kwargs={"features_extractor_kwargs": {}, "activation_fn": nn.ReLU},
        buffer_size=100_000, learning_rate=1e-4, batch_size=32, gamma=0.99, learning_starts=0,
        target_update_interval=1000, train_freq=4, gradient_steps=1, exploration_fraction=DECAY / a.steps,
        exploration_final_eps=0.01, seed=a.seed)
    model.learn(total_timesteps=a.steps)  # epsilon: 1 -> 0.01 over the first 500k steps, as in the reruns
    print(f"c = {a.c}, seed = {a.seed}, trained {model.num_timesteps} steps, final epsilon {model.exploration_rate:.3f}")
    for label, eps in [("greedy", 0.0), ("epsilon 0.05", 0.05)]:
        eps_out = trace(model, a.c, eps=eps, seed=a.seed)
        tot = Counter()
        for e in eps_out:
            tot.update(e["events"])
        print(f"\n{label}: totals over {len(eps_out)} episodes: {dict(tot)}")
        for e in eps_out[:3]:
            print("  ", json.dumps(e))


if __name__ == "__main__":
    main()
