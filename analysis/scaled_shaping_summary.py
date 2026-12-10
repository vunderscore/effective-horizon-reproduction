"""Summarise theory values for the scaled-shaping MDPs (Claim 3 dose-response).

For each experiment and shaping strength c, prints k_min, EPW, the effective horizon H (k = 1 GORP bound,
authors' Julia code), the bound T^2 A^H, and the exact optimal return / P(random episode optimal).
c = 0 and c = 1 use the dataset's own analysis (summary.csv) for k_min, EPW and H; we also print our
recomputed c = 0 values where available as a check.

Usage (from the repo root, after build_scaled_shaping.py and run_scaled_shaping_julia.sh):
    python analysis/scaled_shaping_summary.py [--bridge ~/data/bridge] [--scaled ~/data/scaled] > results/scaled_shaping/output.txt
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from build_scaled_shaping import EXPERIMENTS, HORIZON, SCALES, returns  # noqa: E402

A = 6  # MiniGrid action count


def theory_table(scaled=os.path.expanduser("~/data/scaled"), verbose=False):
    """One row per (experiment, c, source) with k_min, EPW, H, bound, optimal return, P(random optimal)."""
    if not os.path.isdir(scaled):
        raise SystemExit(f"Theory values need the built bonus-strength MDPs in {scaled} "
                         "(README, Claim 3: build_scaled_shaping.py, then run_scaled_shaping_julia.sh).")
    ds = pd.read_csv("data/summary.csv").set_index("mdp_name")
    table = []
    if verbose:
        print(f"{'MDP':44s} {'c':>4s} {'src':>7s} {'k_min':>5s} {'EPW':>4s} {'H':>7s} {'T^2A^H':>10s} "
              f"{'opt':>6s} {'P(rand opt)':>11s}  dataset PPO / DQN")
    for base, shaped in EXPERIMENTS:
        for c in sorted(SCALES):
            name = f"{base.replace('-v0', '')}-{shaped}_c{c:g}"
            d = os.path.join(scaled, name)
            if not os.path.exists(os.path.join(d, "consolidated.npz")):
                continue
            z = np.load(os.path.join(d, "consolidated.npz"))
            opt, _, p = returns(z["transitions"], z["rewards"])
            ref = {0.0: base, 1.0: base.replace("-v0", f"-{shaped}-v0")}.get(c)
            rows = []
            if ref is not None:
                r = ds.loc[ref]
                rows.append(("dataset", r.k_min, r.epw, r.effective_horizon,
                             f"{r.sample_complexity_ppo:.3g} / {r.sample_complexity_dqn:.3g}"))
            fa, fb = os.path.join(d, "consolidated_analyzed.json"), os.path.join(d, "consolidated_gorp_bounds.json")
            if os.path.exists(fa) and os.path.exists(fb):
                an, bo = json.load(open(fa)), json.load(open(fb))
                h = bo["effective_horizon"]
                rows.append(("ours", an["min_k"], an["epw"], np.inf if h is None else float(h), ""))
            if not rows:
                rows.append(("missing", np.nan, np.nan, np.nan, ""))
            for src, k, epw, h, rl in rows:
                bound = HORIZON ** 2 * A ** h if np.isfinite(h) else np.inf
                table.append(dict(env=f"{base.replace('-v0', '')}-{shaped}-v0", c=c, src=src, k_min=k, epw=epw,
                                  H=h, bound=bound, optimal=opt, p_rand=p))
                if verbose:
                    print(f"{base.replace('MiniGrid-', '').replace('-v0', ''):44s} {c:4g} {src:>7s} {k:5.0f} {epw:4.0f} "
                      f"{h:7.3f} {bound:10.3g} {opt:6.2f} {p:11.3g}  {rl}")
    return pd.DataFrame(table)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scaled", default=os.path.expanduser("~/data/scaled"))
    a = ap.parse_args()
    theory_table(a.scaled, verbose=True)


if __name__ == "__main__":
    main()
