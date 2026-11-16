"""Claim 4: do H, EPW, 1/P(random optimal) and UCB predict PPO/DQN sample complexity on our own tasks?

Written before the runs (16 Nov 2026), so the analysis is fixed in advance. Inputs: data/custom_mdps/summary.csv
(analysis/custom_theory.py) and results/custom/aggregated.csv (scripts/score_runs.py; rule R3, median over 5
seeds, min over 2 settings, cap 2M).

Three views:
  1. Table 2 metrics over all 18 tasks (analysis/table2.metrics): Spearman over solved tasks, median ratio,
     AUROC and accuracy for "solved by 2M".
  2. Planned pairwise comparisons, each built so that the predictors disagree:
       Coins vs Sparse (same layout)    H: easier    1/P: same    EPW: easier
       Trap vs Sparse (same layout)     H: harder    1/P: about the same
       Delayed vs Dense (same T)        H: same      EPW: much harder    1/P: same
       Delayed vs Sparse (same T)       H: much easier   EPW: same   1/P: same
     For each pair: predicted direction per predictor (25% band, as in analysis/shaping_kinds_runs.py) and the
     measured direction.
  3. Per-task table.

Usage (from the repo root): python analysis/custom_runs.py > results/custom_envs/runs.txt
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from table2 import metrics  # noqa: E402

pd.set_option("display.width", 220)
PREDICTORS = {"H": "pred_H", "EPW": "pred_EPW", "1/P": "pred_1/P", "UCB": "pred_UCB"}
BAND = 0.25
WORD = {-1: "easier", 0: "same", 1: "harder", 2: "unsolved"}


def direction(x, x0, band=BAND):
    if not np.isfinite(x):
        return 0 if not np.isfinite(x0) else 2
    if not np.isfinite(x0):
        return -1
    v = np.log(x / x0)
    return 0 if abs(v) <= np.log1p(band) else int(np.sign(v))


def pairs(t):
    out = []
    for size in ["S", "M", "L"]:
        sp = f"MiniGrid-EHRCorridor{size}-Sparse"
        out.append((f"Coins vs Sparse ({size})", f"MiniGrid-EHRCorridor{size}-Coins", sp))
        out.append((f"Trap vs Sparse ({size})", f"MiniGrid-EHRCorridor{size}-Trap", sp))
    for T in [5, 10, 20]:
        out.append((f"Delayed vs Dense (T={T})", f"fig2_delayed_T{T}_A4", f"fig2_dense_T{T}_A4"))
        out.append((f"Delayed vs Sparse (T={T})", f"fig2_delayed_T{T}_A4", f"fig2_sparse_T{T}_A4"))
    return out


def main():
    t = pd.read_csv("data/custom_mdps/summary.csv").set_index("task")
    agg = pd.read_csv("results/custom/aggregated.csv")
    agg["task"] = agg.env.str.replace("EHR/", "").str.replace("-v0", "")
    for algo in ["PPO", "DQN"]:
        a = agg[agg.algo == algo].set_index("task")
        t[f"{algo}_steps"] = a.R3.reindex(t.index)

    print("===== Per task (R3 steps; inf = median seed unsolved by 2M)")
    show = t[["family", "size", "S", "optimal_return", "p_random_optimal", "k_min", "EPW", "H",
              "pred_H", "pred_EPW", "pred_1/P", "PPO_steps", "DQN_steps"]].copy()
    for c in ["p_random_optimal", "pred_H", "pred_EPW", "pred_1/P", "PPO_steps", "DQN_steps"]:
        show[c] = show[c].map(lambda v: "inf" if not np.isfinite(v) else f"{v:.3g}")
    print(show.to_string())

    print("\n===== Table 2 metrics over the 18 tasks")
    for algo in ["PPO", "DQN"]:
        emp = t[f"{algo}_steps"].values
        print(f"{algo}: solved {int(np.isfinite(emp).sum())} of {len(emp)}")
        for name, col in PREDICTORS.items():
            rho, ratio, auroc, acc = metrics(t[col].values, emp)
            print(f"  {name:4s} Spearman {rho:+.2f}  median ratio {ratio:10.3g}  AUROC {auroc:.2f}  accuracy {acc:.2f}")

    print("\n===== Planned comparisons: predicted vs measured direction (±25% = 'same')")
    rows = []
    for label, x, y in pairs(t):
        r = {"comparison": label}
        for name, col in PREDICTORS.items():
            r[name] = WORD[direction(t.loc[x, col], t.loc[y, col])]
        for algo in ["PPO", "DQN"]:
            r[f"{algo} measured"] = WORD[direction(t.loc[x, f"{algo}_steps"], t.loc[y, f"{algo}_steps"])]
        rows.append(r)
    c = pd.DataFrame(rows)
    print(c.to_string(index=False))
    print("\nRight (predicted direction = measured; 'harder' also counts when the run is unsolved):")
    for algo in ["PPO", "DQN"]:
        m = c[f"{algo} measured"]
        right = {name: int(((c[name] == m) | ((c[name] == "harder") & (m == "unsolved"))).sum())
                 for name in PREDICTORS}
        print(f"  {algo}: " + ", ".join(f"{k} {v}/{len(c)}" for k, v in right.items()))


if __name__ == "__main__":
    main()
