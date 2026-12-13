"""Claim 4: exact chance that a random player reaches the goal or the decoy, for every corridor task.

Added 13 Dec 2026. analysis/trap_distance_random.py estimates these chances from 20,000 sampled games, and only
for the medium corridor. Here they are computed exactly, by dynamic programming over (state, step) on the same
checked tables (data/custom_tables/custom), for all sizes: S, M and L (decoy 2 cells behind the start) and the
medium corridor with the decoy 5 and 8 cells behind (Md5, Md8). Uniformly random actions, 100 steps, as in training.

The goal column must equal P(random optimal) in results/custom_envs/check.txt (it does), which checks the method.

Usage (from the repo root): python analysis/decoy_exact.py > results/custom_envs/decoy_exact.txt
"""
from pathlib import Path

import numpy as np

T = 100
ROOT = Path("data/custom_tables/custom")
LAYOUTS = [("S", 2), ("M", 2), ("L", 2), ("Md5", 5), ("Md8", 8)]


def exact(path):
    """P(the episode ends at the goal), P(it ends at the decoy), under uniformly random actions for T steps."""
    z = np.load(path)
    tr, R = z["transitions"], z["rewards"]
    n, n_act = tr.shape
    dist = np.zeros(n)
    dist[0] = 1.0
    goal = decoy = 0.0
    for _ in range(T):
        new = np.zeros(n)
        for a in range(n_act):
            p = dist / n_act
            end = tr[:, a] < 0
            goal += p[end & (R[:, a] > 0.9)].sum()
            decoy += p[end & (R[:, a] > 0.4) & (R[:, a] < 0.6)].sum()
            np.add.at(new, tr[~end, a], p[~end])
        dist = new
    return goal, decoy


def main():
    print(f"{'task':34s} {'decoy behind start':>18s} {'P(goal)':>10s} {'P(decoy)':>9s}")
    for layout, k in LAYOUTS:
        for rt in ["Sparse", "Trap"]:
            g, d = exact(ROOT / f"MiniGrid-EHRCorridor{layout}-{rt}-v0" / "consolidated.npz")
            where = f"{k} cells" if rt == "Trap" else "-"
            print(f"{f'MiniGrid-EHRCorridor{layout}-{rt}':34s} {where:>18s} {g:10.3%} {d:9.1%}")


if __name__ == "__main__":
    main()
