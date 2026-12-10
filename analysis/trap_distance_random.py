"""Claim 4 optional test: how often does a random player reach the decoy, and the goal, when the decoy is 2, 5 or 8
cells behind the start (corridor M)? 20,000 random episodes per task on the exact tables (~/data/custom), 100 steps.

Usage (from the repo root): python analysis/trap_distance_random.py > results/custom_envs/trap_distance_random.txt
"""
import os

import numpy as np

N, T = 20_000, 100


def main():
    rng = np.random.default_rng(0)
    print(f"{'task':36s} {'reaches goal':>13s} {'reaches decoy':>14s}")
    for layout, k in [("M", 2), ("Md5", 5), ("Md8", 8)]:
        for rt in ["Sparse", "Trap"]:
            z = np.load(os.path.expanduser(f"~/data/custom/MiniGrid-EHRCorridor{layout}-{rt}-v0/consolidated.npz"))
            tr, R = z["transitions"], z["rewards"]
            goal = decoy = 0
            for _ in range(N):
                s = 0
                for a in rng.integers(0, tr.shape[1], T):
                    if tr[s, a] < 0:
                        goal += R[s, a] > 0.9
                        decoy += 0.4 < R[s, a] < 0.6
                        break
                    s = tr[s, a]
            print(f"{f'corridor M, decoy {k} behind ({rt})':36s} {goal / N:13.2%} {decoy / N:14.1%}")


if __name__ == "__main__":
    main()
