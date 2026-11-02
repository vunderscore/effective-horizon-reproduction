"""Compare the paper's published numbers (arXiv v3, Table G.4) with the BRIDGE dataset
(summary.csv), and recompute the paper's Table 1 and Table 2 from both sources.

Run from the repository root:
    python analysis/compare_paper_dataset.py > results/dataset_comparison/output.txt
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from load import load  # noqa: E402
from table2 import bounds, metrics, table2  # noqa: E402

pd.set_option("display.width", 200)
fin = np.isfinite
m = load()
fmt = lambda df: df.to_string(index=False, float_format=lambda x: f"{x:.3g}")  # noqa: E731

print(f"Matched MDPs: {(m._merge == 'both').sum()} of 155\n")

print("=== 1. Effective-horizon bound: paper Table G.4 vs dataset (= paper Table G.3) ===")
r = np.log10(m.eh_bound_csv) - np.log10(m.eh_bound)
print(f"Agree (within 0.05 orders of magnitude): {(r.abs() < 0.05).sum()} of 155")
x = m.loc[r.abs() >= 0.05, ["paper_name", "horizon", "num_actions", "effective_horizon", "eh_bound", "eh_bound_csv"]].copy()
x["H_implied_by_G4"] = np.log(x.eh_bound / x.horizon**2) / np.log(x.num_actions)
print(x.round(2).to_string(index=False))

print("\n=== 2. Empirical sample complexities: paper G.4 vs dataset ===")
for alg, col in [("ppo", "sample_complexity_ppo"), ("dqn", "sample_complexity_dqn"), ("gorp", "sample_complexity_gorp")]:
    p, c = m[alg], m[col]
    both = fin(p) & fin(c)
    ratio = np.maximum(p / c, c / p)[both]
    print(f"{alg.upper()}: solved in paper {fin(p).sum()}, in dataset {fin(c).sum()}; "
          f"solved only in paper {(fin(p) & ~fin(c)).sum()}, only in dataset {(~fin(p) & fin(c)).sum()}")
    print(f"   both solved n={both.sum()}: median ratio {ratio.median():.2f}, "
          f"median dataset/paper {(c / p)[both].median():.2f}, >10x apart: {(ratio > 10).sum()}")
    for o in ["atari", "procgen", "minigrid"]:
        sel = both & (m.origin == o)
        print(f"     {o:8s} n={sel.sum():3d} median ratio {np.maximum(p / c, c / p)[sel].median():.2f}")
for col, name in [("sample_complexity_ppo", "dataset PPO"), ("sample_complexity_dqn", "dataset DQN"), ("ppo", "paper PPO"), ("dqn", "paper DQN")]:
    v = m[col][fin(m[col])]
    print(f"Smallest {name} values: {sorted(v.astype(int).tolist())[:10]}")

print("\n=== 3. Table 1 (claim C1): 1-QVI-solvable vs PPO solves within 5M ===")
for src, c in [("paper G.4", "ppo"), ("dataset", "sample_complexity_ppo")]:
    t = pd.crosstab(m.k_min == 1, fin(m[c]), rownames=["1-QVI-solvable"], colnames=[f"PPO solved ({src})"])
    print(t)
    print(f"share 1-QVI overall {np.mean(m.k_min == 1):.2f}; among PPO-solved {np.mean(m.k_min[fin(m[c])] == 1):.2f}\n")

print("=== 4. Table 2 recomputed ===")
cfg = [
    ("(A) paper G.4 numbers (validates our implementation against the printed Table 2)", {"PPO": "ppo", "DQN": "dqn"}, "eh_bound"),
    ("(B) paper empirical numbers + EH bound consistent with G.3/dataset", {"PPO": "ppo", "DQN": "dqn"}, "eh_bound_csv"),
    ("(C) dataset summary.csv only", {"PPO": "sample_complexity_ppo", "DQN": "sample_complexity_dqn"}, "eh_bound_csv"),
]
for title, cols, eh in cfg:
    print(title)
    print(fmt(table2(m, cols, eh, extra={"Other deep RL": None})))
    print()

print("=== 5. Bootstrap (2000 resamples of MDPs): effective horizon vs EPW ===")
rng = np.random.default_rng(0)
for title, cols, eh in [cfg[0], cfg[2]]:
    b = bounds(m, eh)
    for alg, col in cols.items():
        e, n, out = m[col].values, len(m), []
        for _ in range(2000):
            i = rng.integers(0, n, n)
            a, c = metrics(b["Effective horizon"].values[i], e[i]), metrics(b["EPW"].values[i], e[i])
            out.append([a[0] - c[0], a[2] - c[2]])
        o = np.array(out)
        ci = lambda j: np.percentile(o[:, j], [2.5, 97.5]).round(2)  # noqa: E731
        print(f"{title[:3]} {alg}: Spearman diff 95% CI {ci(0)} (P>0: {np.mean(o[:, 0] > 0):.2f}); "
              f"AUROC diff 95% CI {ci(1)} (P>0: {np.mean(o[:, 1] > 0):.2f})")
