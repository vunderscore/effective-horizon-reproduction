"""Claim 2 'why': why does 1/P(random episode optimal) predict PPO/DQN about as well as the effective horizon?

Measures how closely the effective-horizon bound T^2 A^H tracks 1/P across the dataset (Spearman, overall and per
benchmark), and how much of log(bound) is explained by log(1/P) plus log(T^2 A) in a simple regression.

Usage (from the repo root): python analysis/why_random_baseline.py > results/why_random_baseline/output.txt
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def main():
    d = pd.read_csv("data/summary.csv")
    d = d[(d.type == "base") & np.isfinite(d.effective_horizon) & (d.reward_optimal_probability > 0)].copy()
    d["bench"] = d.mdp_name.str.split("-").str[0].str.replace("MiniGrid", "MiniGrid")
    d.loc[d.mdp_name.str.contains("_"), "bench"] = d.mdp_name.str.split("_").str[0]
    d["log_eh_bound"] = 2 * np.log10(d.horizon) + d.effective_horizon * np.log10(d.num_actions)
    d["log_invP"] = -np.log10(d.reward_optimal_probability)
    print(f"MDPs with finite H and P > 0: {len(d)}")
    r = spearmanr(d.log_eh_bound, d.log_invP).correlation
    print(f"Spearman(log T^2A^H, log 1/P) overall: {r:.2f}")
    for b, g in d.groupby("bench"):
        if len(g) >= 5:
            print(f"  {b:12s} n={len(g):3d}  Spearman {spearmanr(g.log_eh_bound, g.log_invP).correlation:.2f}")
    X = np.c_[np.ones(len(d)), d.log_invP, 2 * np.log10(d.horizon) + np.log10(d.num_actions)]
    coef, *_ = np.linalg.lstsq(X, d.log_eh_bound, rcond=None)
    pred = X @ coef
    r2 = 1 - np.sum((d.log_eh_bound - pred) ** 2) / np.sum((d.log_eh_bound - d.log_eh_bound.mean()) ** 2)
    print(f"Regression log bound ~ a + b log(1/P) + c log(T^2 A): b = {coef[1]:.2f}, c = {coef[2]:.2f}, R^2 = {r2:.2f}")
    print("\nWhere they disagree most (|rank difference| largest):")
    d["rank_eh"], d["rank_p"] = d.log_eh_bound.rank(), d.log_invP.rank()
    d["rank_diff"] = d.rank_eh - d.rank_p
    print(d.reindex(d.rank_diff.abs().sort_values(ascending=False).index)[
        ["mdp_name", "effective_horizon", "reward_optimal_probability", "k_min", "rank_diff"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
