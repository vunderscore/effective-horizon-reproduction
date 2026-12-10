"""Claim 4: check that each custom environment's exact table (built by the authors' construct_mdp.jl) matches the
environment the agents are trained on, and print the numbers the predictions need.

Check: 2,000 random-action episodes per corridor task, played in the real environment
(BRIDGE/MiniGrid-EHRCorridor*, scripts/custom_envs.py) and followed in the table from state 0 with the same
actions; every step's reward and episode end must agree. (The Figure 2 toy tasks are played straight from their
tables, so they need no check.)

Also prints, per task: number of states, optimal return, and P(random episode optimal), from the exact table
(analysis/build_scaled_shaping.returns).

Usage (from the repo root; needs ~/data/custom from construct_mdp.jl):
    python analysis/check_custom_envs.py > results/custom_envs/check.txt
"""
import os
import sys

import gymnasium as gym
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import custom_envs  # noqa: E402
from build_scaled_shaping import returns  # noqa: E402
from custom_envs import LAYOUT_REWARDS, LAYOUTS, REWARD_TYPES, TOY_KINDS, TOY_T, TOY_DIR, corridor_id, toy_name  # noqa: E402

N_EPISODES = 2000


def main():
    root = os.path.expanduser("~/data/custom")
    rng = np.random.default_rng(0)
    all_ok = True
    print(f"{'task':40s} {'states':>6s} {'optimal':>8s} {'P(rand opt)':>12s}  check")
    for layout in LAYOUTS:
        for rt in LAYOUT_REWARDS[layout]:
            name = corridor_id(layout, rt)
            z = np.load(os.path.join(root, name, "consolidated.npz"))
            tr, R = z["transitions"].astype(np.int64), z["rewards"].astype(np.float64)
            env = gym.make(f"BRIDGE/{name}")
            bad = 0
            for ep in range(N_EPISODES):
                env.reset(seed=ep)
                s = 0
                for t in range(100):
                    a = int(rng.integers(tr.shape[1]))
                    _, r, term, trunc, _ = env.step(a)
                    if abs(r - R[s, a]) > 1e-6 or term != (tr[s, a] < 0):
                        bad += 1
                        break
                    if term or trunc:
                        break
                    s = tr[s, a]
            opt, _, p = returns(tr, R.astype(np.float32))
            ok = bad == 0
            all_ok &= ok
            print(f"{name:40s} {len(tr):6d} {opt:8.3f} {p:12.3g}  {'OK' if ok else f'{bad} episodes disagree'}")
    for kind in TOY_KINDS:
        for T in TOY_T:
            z = np.load(os.path.join(TOY_DIR, toy_name(kind, T), "consolidated.npz"))
            opt, _, p = returns_toy(z["transitions"].astype(np.int64), z["rewards"].astype(np.float64), T)
            print(f"{toy_name(kind, T):40s} {len(z['transitions']):6d} {opt:8.3f} {p:12.3g}  (played from table)")
    print("\nALL OK" if all_ok else "\nSOME CHECKS FAILED")


def returns_toy(tr, R, T):
    """Optimal return and P(random episode optimal) for a toy task with horizon T (exact, by dynamic programming
    over the distribution of returns)."""
    S, A = tr.shape
    nxt, term = np.maximum(tr, 0), tr < 0
    V = np.zeros(S)
    for _ in range(T):
        V = (R + np.where(term, 0, V[nxt])).max(1)
    opt = V[0]
    # P(random optimal): probability that a uniformly random episode reaches the optimal return
    from collections import defaultdict
    dist = {0: {0.0: 1.0}}
    p_opt = 0.0
    for t in range(T):
        new = defaultdict(lambda: defaultdict(float))
        for s, d in dist.items():
            for a in range(A):
                for g, pr in d.items():
                    g2, pr2 = round(g + R[s, a], 9), pr / A
                    if term[s, a] or t == T - 1:
                        if g2 >= opt - 1e-9:
                            p_opt += pr2
                    else:
                        new[nxt[s, a]][g2] += pr2
        dist = new
    return opt, None, p_opt


if __name__ == "__main__":
    main()
