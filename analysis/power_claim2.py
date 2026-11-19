"""Claim 2: how many tasks would we need for H's lead over EPW to become statistically clear?

Our reruns (12 MiniGrid tasks, analysis/table2_reruns.py) give H minus EPW in Spearman correlation of about +0.15,
with a game-clustered 95% interval that includes 0 (e.g. PPO R3: +0.15 [-0.05, +0.52]). Two estimates:

1. Scaling our own interval. Interval width shrinks roughly like 1/sqrt(N), so the interval would exclude 0 once
   its lower half-width drops below the observed lead: N ~ 12 * (half-width / lead)^2.

2. Simulation on the paper's own numbers (Table G.4, analysis/load.py): treat the paper's PPO/DQN sample
   complexities on all BRIDGE tasks as the population. For each N, draw N tasks at random (without replacement),
   compute the game-clustered bootstrap 95% interval of H minus EPW, and count how often it lies above 0 ("power").
   Separately for all benchmarks and for MiniGrid only (33 tasks, so N up to 33).

Settings: 300 draws per N, 400 bootstrap resamples per draw, np.random.default_rng(0). Spearman over solved tasks,
as in Table 2 (log of bound vs log of steps).

Usage (from the repo root): python analysis/power_claim2.py > results/power_claim2/output.txt
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(__file__))
from load import load  # noqa: E402
from table2 import bounds  # noqa: E402

DRAWS, BOOT = 300, 400
rng = np.random.default_rng(0)


def game(row):
    import re
    n, o = row.mdp_name, row.origin
    if o == "atari":
        return "atari:" + re.match(r"(.+)_\d+_fs\d+$", n).group(1)
    if o == "procgen":
        return "procgen:" + n.split("_")[0]
    tok = n.replace("MiniGrid-", "").split("-")[0]
    return "minigrid:" + re.sub(r"(S\d.*|\d.*)$", "", tok)


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return np.nan if d == 0 else (rx * ry).sum() / d


def diff(h, w, e):
    ok = np.isfinite(e)
    if ok.sum() < 4:
        return np.nan
    le = np.log(e[ok])
    return spearman(np.log(h[ok]), le) - spearman(np.log(w[ok]), le)


def clustered_lower(h, w, e, g):
    groups = [np.where(g == u)[0] for u in np.unique(g)]
    out = []
    for _ in range(BOOT):
        i = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        out.append(diff(h[i], w[i], e[i]))
    out = np.array(out)
    out = out[np.isfinite(out)]
    return np.percentile(out, 2.5) if len(out) else np.nan


def main():
    print("1. Scaling our own interval (12 MiniGrid tasks, game-clustered, from results/table2_reruns/output.txt)")
    for label, lead, lo in [("PPO R3", 0.15, -0.05), ("DQN R3", 0.14, -0.03), ("PPO paper numbers", 0.07, -0.08)]:
        half = lead - lo
        print(f"   {label}: lead {lead:+.2f}, lower half-width {half:.2f}  ->  about {12 * (half / lead) ** 2:.0f} tasks")

    m = load()
    m = m[m._merge == "both"].reset_index(drop=True)
    m["game"] = m.apply(game, axis=1)
    b = bounds(m, "eh_bound")
    h, w = np.asarray(b["Effective horizon"], float), np.asarray(b["EPW"], float)
    print("\n2. Simulation on the paper's numbers (Table G.4): share of random task sets whose 95% interval "
          "of H minus EPW lies above 0")
    for name, sub in [("all benchmarks", np.ones(len(m), bool)), ("MiniGrid only", (m.origin == "minigrid").values)]:
        for algo in ["ppo", "dqn"]:
            e = m[algo].values.astype(float)
            full = diff(h[sub], w[sub], e[sub])
            Ns = [12, 24, 48, 96, int(sub.sum())] if name == "all benchmarks" else [12, 18, 24, int(sub.sum())]
            cells = []
            for N in Ns:
                idx_all = np.where(sub)[0]
                hits = []
                for _ in range(DRAWS if N < len(idx_all) else 1):
                    i = rng.choice(idx_all, N, replace=False)
                    hits.append(clustered_lower(h[i], w[i], e[i], m.game.values[i]) > 0)
                cells.append(f"N={N}: {np.mean(hits):.0%}" if N < len(idx_all)
                             else f"N={N} (all): {'above 0' if hits[0] else 'includes 0'}")
            print(f"   {name}, {algo.upper()} (lead on all {int(sub.sum())} tasks: {full:+.2f}): " + ", ".join(cells))


if __name__ == "__main__":
    main()
