"""Claim 4 follow-up: does the EXACT effective horizon predict PPO/DQN better than the authors' upper bound?

Spearman correlation (log bound vs log steps) over the 12 rerun MiniGrid MDPs, for three versions of
T^2 A^H: the authors' bound (dataset), our exact H_1 with uniform ties, and our exact H_1 with
lowest-index ties. Steps: paper Table G.4 and our reruns (released-code rule R3).

Usage (from the repo root, after own_effective_horizon.py and table2_reruns.py):
    python analysis/own_eh_table2.py > results/own_effective_horizon/table2_exact.txt
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))
from load import load  # noqa: E402

rng = np.random.default_rng(0)
B = 2000


def rho(b, e):
    ok = np.isfinite(e) & np.isfinite(b)
    return spearmanr(np.log10(b[ok]), np.log10(e[ok])).correlation


def main():
    own = pd.read_csv("results/own_effective_horizon/rows.csv")
    own["mdp_name"] = "MiniGrid-" + own.mdp + "-v0"
    agg = pd.read_csv("results/reruns/aggregated.csv")
    m = load()
    m = m[(m._merge == "both") & m.mdp_name.isin(agg.env)].merge(own, on="mdp_name")
    T, A = m.horizon.astype(float), m.num_actions.astype(float)
    bounds = {
        "authors' bound (dataset)": T**2 * A**m.H1_bound_auth,
        "exact H_1, uniform ties": T**2 * A**m.H1_exact_ours,
        "exact H_1, lowest-index ties": T**2 * A**m.H1_exact_first_ties,
    }
    print(f"MDPs: {len(m)}\n")
    print(f"{'H version':32s} " + " ".join(f"{c:>14s}" for c in ["paper PPO", "paper DQN", "rerun PPO R3", "rerun DQN R3", "paper GORP"]))
    for name, b in bounds.items():
        vals = []
        for alg, col in [("PPO", "ppo"), ("DQN", "dqn")]:
            vals.append(rho(b.values, m[col].values.astype(float)))
        for alg in ["PPO", "DQN"]:
            e = agg[agg.algo == alg].set_index("env").R3.reindex(m.mdp_name).values
            vals.append(rho(b.values, e))
        vals.append(rho(b.values, m.gorp.values.astype(float)))
        print(f"{name:32s} " + " ".join(f"{v:14.2f}" for v in vals))
    print("\nMedian ratio max(bound/steps, steps/bound) vs paper GORP (solved MDPs):")
    g = m.gorp.values.astype(float)
    ok = np.isfinite(g)
    for name, b in bounds.items():
        r = np.exp(np.abs(np.log(b.values[ok]) - np.log(g[ok])))
        print(f"  {name:32s} {np.median(r):6.2f}x")


if __name__ == "__main__":
    main()
