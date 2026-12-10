"""Claim 3 dose-response: PPO and DQN sample complexity at each shaping strength c vs the theory's prediction.

Joins the theory table (analysis/scaled_shaping_summary.py; dataset values for c = 0 and 1) with our
PPO and DQN runs (results/shaping: 2 settings x 5 seeds per c, cap 2M steps), and shows the most common
episode return late in training (to see where an agent gets stuck).

Usage (from the repo root, needs ~/data/scaled for the theory values):
    python analysis/shaping_runs.py > results/shaping_runs/output.txt
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from scaled_shaping_summary import theory_table  # noqa: E402

RULES = ["R1", "R2", "R3", "R4"]
pd.set_option("display.width", 220)


def main():
    th = theory_table()
    th = th.sort_values("src").drop_duplicates(["env", "c"], keep="first")  # "dataset" before "ours"
    th["label"] = [f"{e.replace('-v0', '')}_c{c:g}".replace("MiniGrid-", "") for e, c in zip(th.env, th.c)]
    runs = pd.read_csv("results/shaping/runs_scored.csv")
    agg = pd.read_csv("results/shaping/aggregated.csv")
    runs["label"] = runs.env.str.replace("MiniGrid-", "").str.replace("-v0", "")
    agg["label"] = agg.env.str.replace("MiniGrid-", "").str.replace("-v0", "")

    ds = pd.read_csv("data/summary.csv").set_index("mdp_name")
    for algo in ["PPO", "DQN"]:
        rows = []
        for _, t in th.iterrows():
            a = agg[(agg.label == t.label) & (agg.algo == algo)]
            if a.empty:
                continue
            a = a.iloc[0]
            r = runs[(runs.label == t.label) & (runs.algo == algo)]
            unsolved = {s_: int((~np.isfinite(g.R3)).sum()) for s_, g in r.groupby("setting")}
            rets = [pd.read_csv(f).ret.tail(2000).round(3)
                    for f in glob.glob(os.path.join("results/shaping", a.env, f"{algo}_*", "episodes.csv"))]
            rets = pd.concat(rets)
            top = rets.value_counts(normalize=True).head(2)
            ref = {0.0: t.env.replace("-" + t.env.split("-")[-2], ""), 1.0: t.env}.get(t.c)
            rows.append({
                "MDP": t.label, "c": t.c, "H": t.H, "EPW": t.epw, "k_min": t.k_min, "optimal": round(t.optimal, 3),
                **{r_: a[r_] for r_ in RULES},
                "dataset": ds[f"sample_complexity_{algo.lower()}"].get(ref, np.nan) if ref else np.nan,
                "R3 unsolved seeds (per setting)": "/".join(str(unsolved[k]) for k in sorted(unsolved)),
                "share of late episodes optimal": round(float(np.mean(np.isclose(rets, t.optimal, atol=1e-3))), 2),
                "most common late return": ", ".join(f"{k:g} ({v:.0%})" for k, v in top.items()),
            })
        out = pd.DataFrame(rows)
        out = out.assign(game=out.MDP.str.split("_c").str[0]).sort_values(["game", "c"]).drop(columns="game")
        fmt = out.copy()
        for c in RULES + ["dataset"]:
            fmt[c] = fmt[c].map(lambda v: "" if pd.isna(v) else ("not by 2M" if not np.isfinite(v) else f"{v:.3g}"))
        setting = "rollout length 128 / 1280" if algo == "PPO" else "epsilon decay over 500k / 5M steps"
        print(f"===== {algo}: median over 5 seeds, min over 2 settings ({setting}). Cap 2M steps.")
        print("'not by 2M' = at least 3 of 5 seeds unsolved by 2M in both settings (the paper's cap is 5M).")
        print("'dataset' = the dataset's own number for c = 0 (base MDP) and c = 1 (the authors' shaped MDP).")
        print("'late' = last 2,000 training episodes of every run (exploring / sampling policy).\n")
        print(fmt.to_string(index=False))
        print()
        print(f"Theory (H) vs {algo}, per game, ordered by c:")
        for game, g in out.groupby(out.MDP.str.split("_c").str[0]):
            g = g.sort_values("c")
            print(f"  {game}")
            for _, x in g.iterrows():
                print(f"    c={x.c:>4g}: H={x.H:6.2f} (EPW {x.EPW:.0f})  ->  {algo} R3 "
                      f"{'not by 2M' if not np.isfinite(x.R3) else f'{x.R3:.3g}'}")
        print()

if __name__ == "__main__":
    main()
