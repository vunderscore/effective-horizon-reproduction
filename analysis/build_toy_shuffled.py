"""Claim 4: Figure 2 toy tasks with the action labels shuffled in every state.

Why (found 19 Nov 2026): in analysis/figure2_synthetic.py the correct action is action 0 at every step. The theory
does not care (H, EPW, k_min and P(random optimal) are unchanged if the actions of any state are relabelled), but a
neural network has an output bias shared by all states. A network that happens to prefer action 0 everywhere walks
the whole path without ever having been rewarded: PPO's greedy policy solved sparse T = 20 (P(random optimal) = 1e-12)
after 9k steps, long before its first rewarded episode (210k+). So the original toys test that shortcut, not
exploration.

Here every state's actions get their own fixed random order, so the correct action differs from step to step.
The order is seeded by (T, state index), and path states are 0..T-1 in all three kinds, so sparse, dense and delayed
share the same sequence of correct actions for a given T: they differ only in their rewards, as in the paper. Writes data/custom_mdps/fig2shuf_<kind>_T<T>_A4/consolidated.npz and prints, per task, the correct action at
each path step.

Usage (from the repo root): python analysis/build_toy_shuffled.py > results/custom_envs/toy_shuffled_build.txt
"""
import os

import numpy as np

KINDS, TS, A = ["sparse", "dense", "delayed"], [5, 10, 20], 4


def main():
    for kind in KINDS:
        for T in TS:
            src = f"data/custom_mdps/fig2_{kind}_T{T}_A{A}/consolidated.npz"
            z = np.load(src)
            tr, R = z["transitions"], z["rewards"]
            perm = np.array([np.random.default_rng([T, i]).permutation(A) for i in range(len(tr))])
            tr2 = np.take_along_axis(tr, perm, axis=1)
            R2 = np.take_along_axis(R, perm, axis=1)
            out = f"data/custom_mdps/fig2shuf_{kind}_T{T}_A{A}"
            os.makedirs(out, exist_ok=True)
            np.savez_compressed(os.path.join(out, "consolidated.npz"), transitions=tr2, rewards=R2)
            # correct action along the path = the new label of old action 0
            s, path = 0, []
            for t in range(T):
                a = int(np.argmax(perm[s] == 0))
                path.append(a)
                if tr2[s, a] < 0:
                    break
                s = tr2[s, a]
            print(f"fig2shuf_{kind}_T{T}_A{A}: correct actions along the path = {path}")


if __name__ == "__main__":
    main()
