"""Claim 4 check: does our exact GORP success probability match the authors' actual GORP runs?

The dataset folders contain gorp_1.json: 101 runs of GORP with k = 1 at one fixed number of rollouts m
(m = timesteps_per_iteration / (A * T)). For each base MiniGrid MDP we compare the fraction of those runs
that reached the optimal return with our exactly computed success probability 1 - P_m(E) at the same m,
under two tie-breaking rules: uniformly random (our reading of the paper's Algorithm 1) and "lowest action
index wins" (what Julia's findmax does in the authors' run_gorp.jl).

Usage (from the repo root):
    python analysis/own_eh_vs_gorp_runs.py [--bridge ~/data/bridge] > results/own_effective_horizon/vs_gorp_runs.txt
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import own_effective_horizon as oeh  # noqa: E402
from own_effective_horizon import failure_prob, optimal_reachable, value_iteration  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge", default=os.path.expanduser("~/data/bridge"))
    a = ap.parse_args()
    ds = pd.read_csv("data/summary.csv").set_index("mdp_name")
    rows = []
    for d in sorted(glob.glob(os.path.join(a.bridge, "mdps", "*"))):
        name = os.path.basename(d)
        g = json.load(open(os.path.join(d, "gorp_1.json")))
        z = np.load(os.path.join(d, "consolidated.npz"))
        tr, R = z["transitions"].astype(np.int64), z["rewards"].astype(np.float64)
        T, A = int(ds.loc[name, "horizon"]), tr.shape[1]
        m = int(round(g["timesteps_per_iteration"] / (A * T)))
        Qr, Qs = value_iteration(tr, R, T)
        opt = Qs[T][0].max()
        obs = np.array(g["final_returns"]) >= opt - 1e-4
        sopt = optimal_reachable(Qs, tr, T)
        row = dict(mdp=name.replace("MiniGrid-", "").replace("-v0", ""), m=m, runs=len(obs),
                   observed_success=round(obs.mean(), 3))
        for label, first in [("uniform_ties", False), ("first_action_wins_ties", True)]:
            oeh.TIE_BREAK["first_wins"] = first
            p = 1 - failure_prob(m, Qr, Qs, tr, sopt, T)
            se = np.sqrt(max(p * (1 - p), 1e-12) / len(obs))
            row[f"exact_{label}"] = round(p, 3)
            row[f"z_{label}"] = round((obs.mean() - p) / se, 2)
        rows.append(row)
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    print()
    print(df.to_string(index=False))
    for label in ["uniform_ties", "first_action_wins_ties"]:
        z = df[f"z_{label}"]
        print(f"{label}: |z| < 2 in {(z.abs() < 2).sum()} of {len(z)} MDPs (about 95% expected if the probabilities are right); "
              f"mean |observed - exact| = {np.mean(np.abs(df.observed_success - df[f'exact_{label}'])):.3f}")


if __name__ == "__main__":
    main()
