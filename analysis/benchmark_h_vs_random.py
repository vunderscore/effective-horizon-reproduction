"""Does H beat the random-play baseline 1/P on each benchmark? (Claim 2, no training needed)

Added 13 Dec 2026. We retrained only MiniGrid, where H and 1/P rank tasks almost identically (Spearman 0.99,
results/why_random_baseline/output.txt), so our runs cannot show whether H adds anything beyond "how often does a
random player win". The paper's own Atari and Procgen numbers can. This script splits the comparison of
results/zero_compute_checks/output.txt (part A: all 155 MDPs pooled) by benchmark and adds intervals.

Per benchmark, source (paper Table G.4 / dataset summary.csv) and algorithm:
  * Spearman correlation with the measured sample complexity (solved MDPs) of the EH bound T^2 A^H, of 1/P and of
    the EPW bound, with the same metric code as Table 2 (analysis/table2.py);
  * 95% interval of EH minus 1/P and of EH minus EPW, resampling whole games within the benchmark (2,000 draws,
    seed 0), as in analysis/zero_compute_checks.py;
  * the share of draws in which EH comes out ahead.
With few games per benchmark (MiniGrid 12, Procgen 14, Atari 39), percentile intervals tend to be too narrow; read
them as a guide.

Usage (from the repo root): python analysis/benchmark_h_vs_random.py > results/zero_compute_checks/benchmark_h_vs_random.txt
"""
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))
from load import load  # noqa: E402
from table2 import bounds  # noqa: E402

B = 2000
SOURCES = {
    "paper (Table G.4)": ({"PPO": "ppo", "DQN": "dqn"}, "eh_bound"),
    "dataset (summary.csv)": ({"PPO": "sample_complexity_ppo", "DQN": "sample_complexity_dqn"}, "eh_bound_csv"),
}


def game(row):
    """Cluster key: the underlying game. Same rule as analysis/zero_compute_checks.py."""
    n, o = row.mdp_name, row.origin
    if o == "atari":
        return "atari:" + re.match(r"(.+)_\d+_fs\d+$", n).group(1)
    if o == "procgen":
        return "procgen:" + n.split("_")[0]
    tok = n.replace("MiniGrid-", "").split("-")[0]
    return "minigrid:" + re.sub(r"(S\d.*|\d.*)$", "", tok)


def rho(pred, emp):
    """Spearman over solved MDPs, as the first value of analysis/table2.metrics (without its AUROC)."""
    conv = np.isfinite(emp)
    return spearmanr(np.log10(pred[conv]), np.log10(emp[conv])).correlation


def boot(pred1, pred2, emp, groups, rng):
    idx = [np.where(groups == u)[0] for u in np.unique(groups)]
    out = []
    for _ in range(B):
        i = np.concatenate([idx[j] for j in rng.integers(0, len(idx), len(idx))])
        if np.isfinite(emp[i]).sum() >= 3:
            out.append(rho(pred1[i], emp[i]) - rho(pred2[i], emp[i]))
    out = np.array(out)
    lo, hi = np.nanpercentile(out, [2.5, 97.5])
    return lo, hi, np.nanmean(out > 0)


def main():
    m = load()
    m = m[m._merge == "both"].reset_index(drop=True)
    m["game"] = m.apply(game, axis=1)
    rng = np.random.default_rng(0)
    print(f"MDPs: {len(m)}; games: {m.game.nunique()} "
          f"(Atari {m[m.origin == 'atari'].game.nunique()}, Procgen {m[m.origin == 'procgen'].game.nunique()}, "
          f"MiniGrid {m[m.origin == 'minigrid'].game.nunique()})")
    print("Spearman over solved MDPs (higher = better ranking); intervals resample whole games within the benchmark.\n")
    for src, (cols, eh) in SOURCES.items():
        b = bounds(m, eh)
        h_all, w_all, p_all = (np.asarray(b["Effective horizon"], float), np.asarray(b["EPW"], float),
                               1 / m.reward_optimal_probability.values)
        rows = []
        for o in ["atari", "procgen", "minigrid", "all"]:
            sel = np.ones(len(m), bool) if o == "all" else (m.origin == o).values
            g = m.game.values[sel]
            for alg, col in cols.items():
                e = m[col].values[sel].astype(float)
                h, w, p = h_all[sel], w_all[sel], p_all[sel]
                lo_p, hi_p, win_p = boot(h, p, e, g, rng)
                lo_w, hi_w, win_w = boot(h, w, e, g, rng)
                rows.append([o, alg, int(np.isfinite(e).sum()), len(np.unique(g)), rho(h, e), rho(p, e), rho(w, e),
                             f"{rho(h, e) - rho(p, e):+.2f} [{lo_p:+.2f}, {hi_p:+.2f}]", f"{win_p:.0%}",
                             f"{rho(h, e) - rho(w, e):+.2f} [{lo_w:+.2f}, {hi_w:+.2f}]", f"{win_w:.0%}"])
        df = pd.DataFrame(rows, columns=["benchmark", "alg", "solved", "games", "EH", "1/P", "EPW",
                                         "EH - 1/P [95%]", "EH ahead", "EH - EPW [95%]", "EH ahead "])
        print(f"[{src}]")
        print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        print()
    print("Reading: on MiniGrid, EH and 1/P are nearly the same number, so neither can beat the other. Where they differ")
    print("(mainly Atari), the comparison uses the paper's or the dataset's training numbers, not runs of ours.")


if __name__ == "__main__":
    main()
