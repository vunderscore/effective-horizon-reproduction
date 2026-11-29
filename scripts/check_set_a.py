"""Pre-flight check for set A (run once on the training machine before `run_rerun_set.py --bridge-shaped`).

For each of the 30 set-A MDPs it checks that:
  * the authors' environment `BRIDGE/<name>` can be built (so no run crashes at the start);
  * 200 random episodes never score above the optimal return in data/summary.csv
    (a higher score would mean the success threshold is wrong and "solved" could never fire);
and it prints the Python / SB3 / torch versions, so they can be compared with the frozen runs.
Takes about 1-3 minutes. Prints ALL OK at the end if nothing is wrong.

Usage (from the repo root): python scripts/check_set_a.py
"""
import os
import sys

import gymnasium as gym
import numpy as np
import stable_baselines3
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_rerun_set import bridge_shaped_envs  # noqa: E402
from train_logged import TOL, lookup_optimal_return  # noqa: E402

import effective_horizon  # noqa: E402,F401  (registers the BRIDGE envs)


def main():
    print(f"python {sys.version.split()[0]}, stable-baselines3 {stable_baselines3.__version__}, "
          f"torch {torch.__version__}, CUDA visible: {torch.cuda.is_available()} (runs use the CPU either way)")
    envs = bridge_shaped_envs()
    print(f"{len(envs)} set-A MDPs (expected 30)")
    rng = np.random.default_rng(0)
    bad = 0
    for name in envs:
        try:
            opt = lookup_optimal_return(name)
            env = gym.make(f"BRIDGE/{name}")
            best = -np.inf
            for ep in range(200):
                env.reset(seed=int(rng.integers(1 << 30)))
                ret, done = 0.0, False
                while not done:
                    _, r, term, trunc, _ = env.step(int(rng.integers(env.action_space.n)))
                    ret += r
                    done = term or trunc
                best = max(best, ret)
            ok = best <= opt + TOL
            bad += not ok
            print(f"  {'OK  ' if ok else 'BAD '} {name:48s} optimal {opt:4.2f}  best random {best:5.2f}")
        except Exception as ex:  # noqa: BLE001
            bad += 1
            print(f"  FAIL {name}: {ex!r}")
    print("ALL OK" if bad == 0 and len(envs) == 30 else f"PROBLEMS: {bad} MDPs, see above")


if __name__ == "__main__":
    main()
