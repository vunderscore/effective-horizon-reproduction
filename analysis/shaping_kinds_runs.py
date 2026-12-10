"""Claim 3, step 4: do H (and EPW, and the random-play baseline) predict how PPO and DQN respond to
different kinds of reward shaping?

Per game (DoorKey-6x6, LavaCrossingS9N1), six versions: no shaping, the authors' bonus, and our four kinds
(analysis/build_shaping_kinds.py). Theory values from analysis/shaping_kinds_theory.py (authors' Julia code).
Runs: results/shaping (2 settings x 5 seeds per version, cap 2M; "none" = c 0 and "authors" = c 1 of the
dose-response runs, which use exactly the base and the authors' shaped MDP). Rule R3 (released code), median over
seeds, min over settings, as everywhere else.

Two summaries per game and algorithm:
  direction  does the predictor get "faster / about the same / slower / unsolved than no shaping" right for each
             kind? A change of under 25% in steps (predicted: T^2 A^H with A = 6, i.e. |dH| < 0.12; or 1/P;
             measured: R3 steps) counts as "about the same". Also reported strictly (no band).
             Predicted inf = unsolved by 2M (EPW is never inf). A predicted "slower" also counts as right when the run
             is unsolved; "unsolved" is right when the run is unsolved, also if the unshaped run is unsolved too.
  spearman   rank correlation over the six versions, unsolved counted as tied slowest (n = 6, descriptive only).

Usage (from the repo root): python analysis/shaping_kinds_runs.py > results/shaping_kinds/runs.txt
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))
from shaping_kinds_theory import KINDS, REF, theory  # noqa: E402

pd.set_option("display.width", 220)
SHORT = {"MiniGrid-DoorKey-6x6": "DoorKey-6x6", "MiniGrid-LavaCrossingS9N1": "LavaCrossingS9N1"}


def p_random_optimal():
    ds = pd.read_csv("data/summary.csv").set_index("mdp_name").reward_optimal_probability
    build = {}
    for line in open("results/shaping_kinds/build.txt").read().splitlines()[1:]:
        parts = line.split()
        build[parts[0].replace("MiniGrid-", "")] = float(parts[3])
    out = {}
    for game, authors in REF.items():
        out[(game, "none")] = ds[f"{game}-v0"]
        out[(game, "authors")] = ds[f"{game}-{authors}-v0"]
        for k in KINDS:
            out[(game, k)] = build[f"{SHORT[game]}-{k}"]
    return out


def run_dirs(game):
    authors = REF[game]
    d = {"none": f"{game}-{authors}-v0_c0", "authors": f"{game}-{authors}-v0_c1"}
    d.update({k: f"{game}-v0_{k}" for k in KINDS})
    return d


BAND = 0.25  # changes smaller than 25% in (predicted or measured) steps count as "about the same"
WORD = {-1: "faster", 0: "same", 1: "slower", 2: "unsolved"}


def sign(x, tol=0.0):
    return 0 if abs(x) <= tol else int(np.sign(x))


def predicted(col, v, v0, band):
    """Direction a predictor implies, from the step count it predicts (T^2 A^H for H and EPW, 1/P for the baseline)."""
    if not np.isfinite(v):
        return 2
    if col == "inv_p_random":
        return sign(np.log(v / v0), np.log1p(band))
    return sign((v - v0) * np.log(6), np.log1p(band))  # A = 6 actions in MiniGrid


def measured(x, x0, band):
    if not np.isfinite(x):
        return 2
    if not np.isfinite(x0):
        return -1  # solved with shaping, unsolved without
    return sign(np.log(x / x0), np.log1p(band))


def main():
    th = theory()
    th["shaping"] = th.shaping.str.replace(r"authors.*", "authors", regex=True)
    pr = p_random_optimal()
    agg = pd.read_csv("results/shaping/aggregated.csv").set_index(["env", "algo"])
    runs = pd.read_csv("results/shaping/runs_scored.csv")
    all_rows = []
    for game in REF:
        for algo in ["PPO", "DQN"]:
            rows = []
            for kind, env in run_dirs(game).items():
                t = th[(th.game == game) & (th.shaping == kind)].iloc[0]
                r = runs[(runs.env == env) & (runs.algo == algo)]
                rows.append(dict(game=SHORT[game], algo=algo, shaping=kind, H=t.H, EPW=t.epw, k_min=t.k_min,
                                 inv_p_random=1 / pr[(game, kind)], steps=agg.loc[(env, algo), "R3"],
                                 unsolved_seeds=f"{int((~np.isfinite(r.R3)).sum())}/{len(r)}"))
            g = pd.DataFrame(rows)
            base = g[g.shaping == "none"].iloc[0]
            for band in [BAND, 0.0]:
                sfx = "" if band else " (strict)"
                for col in ["H", "EPW", "inv_p_random"]:
                    pred, ok = [], []
                    for _, x in g.iterrows():
                        if x.shaping == "none":
                            pred.append("")
                            ok.append("")
                            continue
                        p = predicted(col, x[col], base[col], band)
                        a = measured(x.steps, base.steps, band)
                        pred.append(WORD[p])
                        ok.append("yes" if p == a or (p == 1 and a == 2) else "no")
                    g[f"{col} says{sfx}"] = pred
                    g[f"{col} right{sfx}"] = ok
            all_rows.append(g)
    out = pd.concat(all_rows)

    print("Shaping kinds: predicted vs measured response, rule R3, cap 2M ('inf' = median seed unsolved by 2M).")
    print("'X says' = what predictor X implies relative to no shaping; 'right' = whether the runs agree.")
    print("(A predicted 'slower' also counts as right when the run is unsolved.)\n")
    for (game, algo), g in out.groupby(["game", "algo"], sort=False):
        print(f"===== {game}, {algo}")
        show = g[["shaping", "H", "EPW", "k_min", "inv_p_random", "steps", "unsolved_seeds",
                  "H says", "H right", "EPW says", "EPW right", "inv_p_random says", "inv_p_random right"]].copy()
        show["inv_p_random"] = show.inv_p_random.map(lambda v: f"{v:.3g}")
        show["steps"] = show.steps.map(lambda v: "inf" if not np.isfinite(v) else f"{v / 1e3:.0f}k")
        print(show.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        y = g.steps.replace(np.inf, 1e12)
        rho = {c: spearmanr(g[c].replace(np.inf, 1e12), y)[0] for c in ["H", "EPW", "inv_p_random"]}
        print("Spearman over the 6 versions (unsolved = tied slowest): "
              + ", ".join(f"{c} {v:+.2f}" for c, v in rho.items()))
        print()

    tot = out[out.shaping != "none"]
    for sfx, label in [("", "25% band"), (" (strict)", "strict, no band")]:
        print(f"===== Direction right, {label} (5 shaped versions per row)")
        tally = tot.groupby(["game", "algo"], sort=False).agg(
            **{c: (f"{c} right{sfx}", lambda s: f"{(s == 'yes').sum()}/{len(s)}") for c in ["H", "EPW", "inv_p_random"]})
        print(tally.to_string())
        print("Total (20 cases): " + ", ".join(f"{c} {(tot[f'{c} right{sfx}'] == 'yes').sum()}/20"
                                              for c in ["H", "EPW", "inv_p_random"]))
        print()
    out.to_csv("results/shaping_kinds/runs_table.csv", index=False)


if __name__ == "__main__":
    main()
