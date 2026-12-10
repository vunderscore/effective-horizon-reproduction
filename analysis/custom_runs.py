"""Claim 4: do H, EPW, 1/P(random optimal) and UCB predict PPO/DQN sample complexity on our own tasks?

Written before the runs (16 Nov 2026), so the analysis is fixed in advance. Inputs: data/custom_mdps/summary.csv
(analysis/custom_theory.py) and results/custom/aggregated.csv (scripts/score_runs.py; rule R3, median over 5
seeds, min over 2 settings, cap 2M).

Main test set (18 tasks): the 9 corridor tasks + the 9 toy tasks with shuffled action labels (fig2shuf_*).
The original toys (fig2_*, correct action always action 0) are analysed separately: a network can learn "press 0"
once for all states, so they test that shortcut rather than exploration (found 19 Nov 2026, after the first runs;
analysis/build_toy_shuffled.py). Everything else below was fixed before the runs.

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


def pairs(t, toy="fig2shuf"):
    out = []
    for size in ["S", "M", "L"]:
        sp = f"MiniGrid-EHRCorridor{size}-Sparse"
        out.append((f"Coins vs Sparse ({size})", f"MiniGrid-EHRCorridor{size}-Coins", sp))
        out.append((f"Trap vs Sparse ({size})", f"MiniGrid-EHRCorridor{size}-Trap", sp))
    for T in [5, 10, 20]:
        out.append((f"Delayed vs Dense (T={T})", f"{toy}_delayed_T{T}_A4", f"{toy}_dense_T{T}_A4"))
        out.append((f"Delayed vs Sparse (T={T})", f"{toy}_delayed_T{T}_A4", f"{toy}_sparse_T{T}_A4"))
    return [p for p in out if p[1] in t.index and p[2] in t.index]


def report(t, title, toy):
    print(f"\n################ {title}")
    print("===== Per task (R3 steps; inf = median seed unsolved by 2M; R1 = first optimal greedy evaluation)")
    show = t[["family", "size", "S", "optimal_return", "p_random_optimal", "k_min", "EPW", "H",
              "pred_H", "pred_EPW", "pred_1/P", "PPO_steps", "DQN_steps", "PPO_R1", "DQN_R1"]].copy()
    for c in ["p_random_optimal", "pred_H", "pred_EPW", "pred_1/P", "PPO_steps", "DQN_steps", "PPO_R1", "DQN_R1"]:
        show[c] = show[c].map(lambda v: "inf" if not np.isfinite(v) else f"{v:.3g}")
    print(show.to_string())

    print(f"\n===== Table 2 metrics over these {len(t)} tasks")
    for algo in ["PPO", "DQN"]:
        emp = t[f"{algo}_steps"].values
        print(f"{algo}: solved {int(np.isfinite(emp).sum())} of {len(emp)}")
        for name, col in PREDICTORS.items():
            rho, ratio, auroc, acc = metrics(t[col].values, emp)
            print(f"  {name:4s} Spearman {rho:+.2f}  median ratio {ratio:10.3g}  AUROC {auroc:.2f}  accuracy {acc:.2f}")

    print("\n===== Planned comparisons: predicted vs measured direction (±25% = 'same')")
    rows = []
    for label, x, y in pairs(t, toy):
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

    # Added 19 Nov 2026 (after the runs): the size of each effect, not only its direction.
    print("\n===== Size of each effect: ratio (first task / second task) of steps, predicted vs measured")
    print("(R3 for PPO; for DQN both R3 and R1, as DQN's R3 on the toys is set by its exploration schedule)")
    fmt = lambda v: "inf" if v == np.inf else ("0" if v == 0 else ("n/a" if not np.isfinite(v) else f"{v:.3g}"))  # noqa: E731
    rows = []
    for label, x, y in pairs(t, toy):
        r = {"comparison": label}
        for name, col in [("H", "pred_H"), ("EPW", "pred_EPW"), ("1/P", "pred_1/P")]:
            with np.errstate(invalid="ignore"):
                r[f"{name} predicts"] = fmt(t.loc[x, col] / t.loc[y, col])
        for algo, col in [("PPO", "PPO_steps"), ("DQN", "DQN_steps"), ("DQN R1", "DQN_R1")]:
            with np.errstate(invalid="ignore"):
                r[f"{algo} measured"] = fmt(t.loc[x, col] / t.loc[y, col])
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    t = pd.read_csv("data/custom_mdps/summary.csv").set_index("task")
    agg = pd.read_csv("results/custom/aggregated.csv")
    agg["task"] = agg.env.str.replace("EHR/", "").str.replace("-v0", "")
    for algo in ["PPO", "DQN"]:
        a = agg[agg.algo == algo].set_index("task")
        t[f"{algo}_steps"] = a.R3.reindex(t.index)
        t[f"{algo}_R1"] = a.R1.reindex(t.index)
    done = t.PPO_steps.notna() & t.DQN_steps.notna()
    # the 9 pre-registered corridors only; the trap-distance layouts (Md5, Md8) belong to the optional test
    corridor = t.index.str.startswith("MiniGrid") & ~t.index.str.contains("Md")
    shuf, orig = t.index.str.startswith("fig2shuf_"), t.index.str.startswith("fig2_")
    if (done & shuf).sum() == shuf.sum():
        report(t[corridor | shuf], "MAIN TEST: 9 corridor tasks + 9 toy tasks with shuffled action labels", "fig2shuf")
    else:
        print(f"(shuffled toy runs not complete: {int((done & shuf).sum())} of {int(shuf.sum())} tasks)")
        report(t[corridor & done], "CORRIDOR TASKS ONLY (shuffled toy runs not complete yet)", "fig2shuf")
    report(t[orig & done], "ORIGINAL TOYS (correct action always 0: tests the shared-preference shortcut)", "fig2")


if __name__ == "__main__":
    main()
