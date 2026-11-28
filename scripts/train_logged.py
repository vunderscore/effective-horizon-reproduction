"""Train PPO or DQN on a BRIDGE MiniGrid MDP and log everything needed to score
every success rule (R1-R5 in notes/claims_and_controls.md) from one run.

Differences from the authors' trainer (effective_horizon/sb3/train.py):
  * no early stopping on the first success; the run continues until every online
    rule has fired plus `--post` steps, or until `--cap` steps;
  * one greedy (deterministic) evaluation episode every `--eval-every` steps
    (authors: every 10,000 steps);
  * every training episode, every evaluation and every PPO rollout boundary is logged;
  * DQN's epsilon schedule is given in absolute steps (`--eps-decay-steps`), so a
    shorter cap does not silently speed up exploration decay.
Environment construction, network (MLP, ReLU), and all other hyperparameters are
copied from the authors' trainer at commit 1a83eb7.

Example:
    python scripts/train_logged.py --algo PPO --env MiniGrid-DoorKey-8x8-v0 \
        --seed 0 --n-steps 128 --out results/reruns
"""
import argparse
import csv
import json
import os
import platform
import sys
import time

import gymnasium as gym
import numpy as np
import pandas as pd
import stable_baselines3
import torch
import torch.nn as nn
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from state_keys import state_key  # noqa: E402
TOL = 1e-6  # tolerance when comparing a return with the optimal return


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=["PPO", "DQN"], required=True)
    p.add_argument("--env", required=True, help="MDP name as in data/summary.csv, e.g. MiniGrid-DoorKey-8x8-v0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-steps", type=int, default=128, help="PPO rollout length per env (paper: 128 or 1280)")
    p.add_argument("--eps-decay-steps", type=int, default=500_000,
                   help="DQN: steps over which epsilon decays (paper: 500k or 5M)")
    p.add_argument("--gamma", type=float, default=0.99, help="paper: 0.99 for PPO/DQN on MiniGrid")
    p.add_argument("--cap", type=int, default=2_000_000, help="hard training budget (paper: 5M)")
    p.add_argument("--post", type=int, default=200_000, help="steps to continue after all online rules fired")
    p.add_argument("--eval-every", type=int, default=1_000)
    p.add_argument("--optimal-return", type=float, default=None,
                   help="default: reward_optimal from data/summary.csv")
    p.add_argument("--out", default=os.path.join(REPO_ROOT, "results", "reruns"))
    p.add_argument("--tag", default="", help="optional extra label for the run directory")
    p.add_argument("--device", default="cpu",
                   help="torch device. Default cpu, as for every run up to 28 Nov 2026 (CPU-only torch); "
                        "pinned so that installing CUDA torch cannot silently move the MiniGrid sets to a GPU")
    p.add_argument("--shaping-kind", default=None, choices=["pbrs_true", "pbrs_line", "pbrs_noisy", "pbrs_noisy001", "pbrs_noisy003", "pbrs_noisy005", "step_penalty"],
                   help="Claim 3 step 4: on a *base* env, add one of our shaping kinds (analysis/build_shaping_kinds.py)")
    p.add_argument("--shaping-scale", type=float, default=None,
                   help="Claim 3: on a *Shaped env, use reward = base + c * shaping (needs --optimal-return)")
    return p.parse_args(argv)


def is_custom(env_name):
    """Our own Claim 4 tasks (scripts/custom_envs.py): MiniGrid-EHRCorridor* (BRIDGE wrappers) and EHR/fig2_*."""
    return env_name.startswith("EHR/") or env_name.startswith("MiniGrid-EHR")


def lookup_optimal_return(env_name):
    if is_custom(env_name):
        d = pd.read_csv(os.path.join(REPO_ROOT, "data", "custom_mdps", "summary.csv"))
        row = d[d.task == env_name.replace("EHR/", "").replace("-v0", "")]
        if len(row) != 1:
            raise ValueError(f"{env_name} not found in data/custom_mdps/summary.csv")
        return float(row.optimal_return.iloc[0])
    d = pd.read_csv(os.path.join(REPO_ROOT, "data", "summary.csv"), index_col=0)
    row = d[d.mdp_name == env_name]
    if len(row) != 1:
        raise ValueError(f"{env_name} not found in data/summary.csv; pass --optimal-return")
    return float(row.reward_optimal.iloc[0])


class _RecordReward(gym.Wrapper):
    """Sits just inside the authors' shaping wrapper and remembers the unshaped reward."""

    def step(self, action):
        out = self.env.step(action)
        self.last = float(out[1])
        return out


class ScaleShaping(gym.Wrapper):
    """reward = base + c * (shaped - base), using the authors' MinigridShapedRewardWrapper unchanged."""

    def __init__(self, env, c):
        super().__init__(env)
        from effective_horizon.envs.minigrid import MinigridShapedRewardWrapper
        w = env
        while not isinstance(w, MinigridShapedRewardWrapper):
            if not hasattr(w, "env"):
                raise ValueError("--shaping-scale needs a *Shaped BRIDGE env")
            w = w.env
        w.env = self.rec = _RecordReward(w.env)
        self.c = c

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        base = self.rec.last
        return obs, base + self.c * (float(r) - base), term, trunc, info


class KindShaping(gym.Wrapper):
    """Our shaping kinds (analysis/build_shaping_kinds.py), applied exactly as in the tabular MDPs.

    Potential-based kinds: reward += Phi(s') - Phi(s), with Phi = 0 when the episode terminates. Phi is looked
    up by a platform-independent key of the BRIDGE StateWrapper's state (scripts/state_keys.py), computed the same
    way for the tabular MDP's states. (A sha1 of the raw pickle differs between Windows and Linux on LavaCrossing.)
    step_penalty: reward -= 0.01 on every step."""

    def __init__(self, env, game, kind):
        super().__init__(env)
        z = np.load(os.path.join(REPO_ROOT, "data", "shaping_potentials", f"{game.replace('-v0', '')}.npz"))
        self.kind, self.penalty = kind, float(z["step_penalty"])
        keys = [str(k) for k in z["state_key"]]
        self.phi = dict(zip(keys, z[f"phi_{kind[5:]}"])) if kind.startswith("pbrs") else None
        self.dist = dict(zip(keys, z["graph_distance"]))
        w = env
        while not hasattr(w, "get_state"):
            w = w.env
        self.state_env = w

    def _key(self):
        return state_key(self.state_env.get_state())

    def reset(self, **kw):
        out = self.env.reset(**kw)
        self.k = self._key()
        if self.k not in self.dist:
            raise KeyError("start state not found in data/shaping_potentials: the environment differs from the "
                           "tabular MDP (check package versions)")
        return out

    def optimal_return(self, base_optimal):
        """Exact optimal return of the shaped MDP from the start state (call after reset)."""
        if self.phi is not None:
            return base_optimal - float(self.phi[self.k])
        return base_optimal - self.penalty * float(self.dist[self.k])

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        if self.phi is None:
            return obs, float(r) - self.penalty, term, trunc, info
        k_next = self._key()
        f = (0.0 if term else float(self.phi[k_next])) - float(self.phi[self.k])
        self.k = k_next
        return obs, float(r) + f, term, trunc, info


def setting_label(a):
    return f"nsteps{a.n_steps}" if a.algo == "PPO" else f"epsdecay{a.eps_decay_steps}"


class RuleLogger(BaseCallback):
    """Logs training episodes, greedy evaluations and PPO rollouts; tracks online rules."""

    def __init__(self, a, opt, eval_env, out_dir):
        super().__init__()
        self.a, self.opt, self.eval_env = a, opt, eval_env
        self.next_eval = a.eval_every
        self.fired = {"R1": None, "R2": None, "R3": None, "R4": None}
        self.window = []          # last 100 training returns (R3)
        self.consec = 0           # consecutive optimal evaluations (R4)
        self.iter_eps = []        # returns of episodes finished in the current iteration (R2)
        self.next_iter = a.eval_every  # DQN iteration boundary (no natural iteration)
        self.n_episodes = 0
        f = lambda n: open(os.path.join(out_dir, n), "w", newline="")  # noqa: E731
        self.f_ep, self.f_ev, self.f_it = f("episodes.csv"), f("evals.csv"), f("iterations.csv")
        self.w_ep, self.w_ev, self.w_it = csv.writer(self.f_ep), csv.writer(self.f_ev), csv.writer(self.f_it)
        self.w_ep.writerow(["step", "env", "ret", "len"])
        self.w_ev.writerow(["step", "ret", "len"])
        self.w_it.writerow(["step", "n_episodes", "n_optimal"])

    def optimal(self, r):
        return r >= self.opt - TOL

    def fire(self, rule):
        if self.fired[rule] is None:
            self.fired[rule] = self.num_timesteps

    def end_iteration(self):
        n_opt = sum(self.optimal(r) for r in self.iter_eps)
        self.w_it.writerow([self.num_timesteps, len(self.iter_eps), n_opt])
        if self.iter_eps and n_opt > len(self.iter_eps) / 2:
            self.fire("R2")
        self.iter_eps = []

    def evaluate(self):
        obs = self.eval_env.reset()
        done, ret, length = False, 0.0, 0
        while not done:
            act, _ = self.model.predict(obs, deterministic=True)
            obs, rew, dones, _ = self.eval_env.step(act)
            ret += float(rew[0]); length += 1; done = bool(dones[0])
        self.w_ev.writerow([self.num_timesteps, ret, length])
        if self.optimal(ret):
            self.fire("R1"); self.consec += 1
            if self.consec >= 3:
                self.fire("R4")
        else:
            self.consec = 0

    def _on_step(self):
        for i, info in enumerate(self.locals["infos"]):
            ep = info.get("episode")
            if ep is not None:
                r = float(ep["r"])
                self.n_episodes += 1
                self.w_ep.writerow([self.num_timesteps, i, r, int(ep["l"])])
                self.iter_eps.append(r)
                self.window = (self.window + [r])[-100:]
                if len(self.window) == 100 and np.median(self.window) >= self.opt - TOL:
                    self.fire("R3")
        if self.a.algo == "DQN" and self.num_timesteps >= self.next_iter:
            self.end_iteration(); self.next_iter += self.a.eval_every
        while self.num_timesteps >= self.next_eval:
            self.evaluate(); self.next_eval += self.a.eval_every
        if all(v is not None for v in self.fired.values()):
            if self.num_timesteps >= max(self.fired.values()) + self.a.post:
                return False
        return True

    def _on_rollout_end(self):
        if self.a.algo == "PPO":
            self.end_iteration()

    def close(self):
        for fh in (self.f_ep, self.f_ev, self.f_it):
            fh.close()


def main(argv=None):
    a = parse_args(argv)
    import effective_horizon  # noqa: F401  (registers BRIDGE envs)
    if is_custom(a.env):
        import custom_envs  # noqa: F401  (registers our Claim 4 tasks)

    env_id = a.env if a.env.startswith("EHR/") else f"BRIDGE/{a.env}"
    if a.shaping_scale is not None and a.optimal_return is None:
        raise ValueError("--shaping-scale needs --optimal-return (see results/scaled_shaping/output.txt)")
    opt = a.optimal_return if a.optimal_return is not None else lookup_optimal_return(a.env)
    if a.shaping_kind is not None and a.optimal_return is None:
        probe = KindShaping(gym.make(env_id), a.env, a.shaping_kind)
        probe.reset(seed=0)
        opt = probe.optimal_return(opt)
    run_name = f"{a.algo}_{setting_label(a)}_seed{a.seed}" + (f"_{a.tag}" if a.tag else "")
    env_dir = a.env if a.shaping_scale is None else f"{a.env}_c{a.shaping_scale:g}"
    if a.shaping_kind is not None:
        env_dir = f"{a.env}_{a.shaping_kind}"
    out_dir = os.path.join(a.out, env_dir.replace("EHR/", ""), run_name)
    os.makedirs(out_dir, exist_ok=True)
    torch.set_num_threads(1)

    def env_creator():
        import effective_horizon  # noqa: F401
        if is_custom(a.env):
            import custom_envs  # noqa: F401
        e = gym.make(env_id)
        if a.shaping_kind is not None:
            return KindShaping(e, a.env, a.shaping_kind)
        return e if a.shaping_scale is None else ScaleShaping(e, a.shaping_scale)

    n_envs = 8 if a.algo == "PPO" else 1
    env = make_vec_env(env_creator, n_envs=n_envs, seed=a.seed, vec_env_cls=DummyVecEnv)
    eval_env = make_vec_env(env_creator, n_envs=1, seed=a.seed, vec_env_cls=DummyVecEnv)
    policy_kwargs = {"features_extractor_kwargs": {}, "activation_fn": nn.ReLU}
    if a.algo == "PPO":
        algo_args = dict(n_steps=a.n_steps, n_epochs=4, batch_size=256, gamma=a.gamma,
                         learning_rate=2.5e-4, clip_range=0.1, vf_coef=0.5, ent_coef=0.01, seed=a.seed)
    else:
        algo_args = dict(buffer_size=100_000, learning_rate=1e-4, batch_size=32, gamma=a.gamma,
                         learning_starts=0, target_update_interval=1000, train_freq=4, gradient_steps=1,
                         exploration_fraction=a.eps_decay_steps / a.cap, exploration_final_eps=0.01,
                         optimize_memory_usage=False, seed=a.seed)
    model = getattr(stable_baselines3, a.algo)("MlpPolicy", env, policy_kwargs=policy_kwargs, device=a.device,
                                               **algo_args)

    meta = dict(vars(a), device_used=str(model.device), env_id=env_id, optimal_return=opt, n_envs=n_envs,
                algo_args=algo_args,
                python=sys.version.split()[0], sb3=stable_baselines3.__version__, torch=torch.__version__,
                platform=platform.platform(), obs_space=str(env.observation_space))
    cb = RuleLogger(a, opt, eval_env, out_dir)
    t0 = time.time()
    try:
        model.learn(total_timesteps=a.cap, callback=cb)
    except BaseException as ex:  # a crashed run must not look like a finished, unsolved one
        meta["error"] = repr(ex)[:500]
        raise
    finally:
        cb.close()
        meta.update(steps=int(model.num_timesteps), wall_seconds=round(time.time() - t0, 1),
                    steps_per_second=round(model.num_timesteps / (time.time() - t0), 1),
                    n_train_episodes=cb.n_episodes, online_rules_first_step=cb.fired,
                    stopped_early=bool(model.num_timesteps < a.cap))
        with open(os.path.join(out_dir, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2, default=str)
    print(json.dumps({k: meta[k] for k in ["env", "algo", "seed", "steps", "wall_seconds",
                                           "steps_per_second", "online_rules_first_step"]}))


if __name__ == "__main__":
    main()
