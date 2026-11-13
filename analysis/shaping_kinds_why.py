"""Claim 3 'why' (theory side): why does H become infinite on LavaCrossing for the new shaping kinds?

Under random play, splits episodes by how they end (goal / lava or other terminal without reward / time-out at
100 steps) and prints the share of each and the mean shaped return of each. If episodes that end in lava get a higher
shaped return than time-outs, random-rollout Q-values (which H is built on) favour moves towards lava.

Usage (from the repo root, needs ~/data/bridge and ~/data/kinds):
    python analysis/shaping_kinds_why.py > results/shaping_kinds/why.txt
"""
import os

import numpy as np

T, N = 100, 20_000
GAMES = ["MiniGrid-DoorKey-6x6", "MiniGrid-LavaCrossingS9N1"]
KINDS = ["pbrs_true", "pbrs_line", "pbrs_noisy", "step_penalty"]


def main():
    bridge, kinds_dir = os.path.expanduser("~/data/bridge"), os.path.expanduser("~/data/kinds")
    rng = np.random.default_rng(0)
    print(f"Random play, {N} episodes per MDP, limit {T} steps. Mean shaped return by how the episode ends.\n")
    print(f"{'MDP':42s} {'goal':>16s} {'lava/other end':>16s} {'time-out':>16s}")
    for game in GAMES:
        z = np.load(os.path.join(bridge, "mdps", game + "-v0", "consolidated.npz"))
        tr, Rb = z["transitions"].astype(np.int64), z["rewards"].astype(np.float64)
        A = tr.shape[1]
        acts = rng.integers(0, A, size=(N, T))
        for kind in ["none"] + KINDS:
            R = Rb if kind == "none" else np.load(
                os.path.join(kinds_dir, f"{game}-{kind}", "consolidated.npz"))["rewards"].astype(np.float64)
            s = np.zeros(N, dtype=np.int64)
            ret, alive = np.zeros(N), np.ones(N, bool)
            end = np.full(N, 2)  # 0 goal, 1 other terminal, 2 time-out
            for t in range(T):
                a = acts[:, t]
                idx = np.where(alive)[0]
                ret[idx] += R[s[idx], a[idx]]
                nxt = tr[s[idx], a[idx]]
                done = nxt < 0
                end[idx[done]] = np.where(Rb[s[idx[done]], a[idx[done]]] > 0.5, 0, 1)
                alive[idx[done]] = False
                s[idx[~done]] = nxt[~done]
            cells = []
            for e in range(3):
                m = end == e
                cells.append(f"{m.mean():6.1%} {ret[m].mean():+8.3f}" if m.any() else f"{'0%':>6s} {'':>8s}")
            print(f"{game.replace('MiniGrid-', '') + ' ' + kind:42s} " + " ".join(f"{c:>16s}" for c in cells))
        print()
    print("Each cell: share of episodes, then their mean shaped return.")


if __name__ == "__main__":
    main()
