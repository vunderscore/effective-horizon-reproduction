"""Claim 4: theory values for our own tasks, written down before any training run.

Per task: states S, actions A, horizon T, optimal return, P(random episode optimal), k_min and EPW
(authors' analyze_mdp.jl), and the effective horizon H (authors' compute_gorp_bounds.jl, k = 1, as for BRIDGE).
From these, each predictor's predicted sample complexity, as in Table 2 (analysis/table2.py):
  H        T^2 A^H
  EPW      T^2 A^EPW
  1/P      1 / P(random episode optimal)
  UCB      S A T
Corridor tasks: tables from construct_mdp.jl (~/data/custom), Julia analysis with horizon 100.
Figure 2 toy tasks: tables and Julia analysis from analysis/figure2_synthetic.py + run_figure2_julia.sh
(~/data/figure2), horizon T; shuffled-label versions from analysis/build_toy_shuffled.py, Julia analysis in
~/data/figure2s (same values, as relabelling actions cannot change them). P(random optimal) for the toys: analysis/check_custom_envs.returns_toy.

Writes data/custom_mdps/summary.csv (read by scripts/train_logged.py for the optimal return) and prints the table.

Usage (from the repo root): python analysis/custom_theory.py > results/custom_envs/theory.txt
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from build_scaled_shaping import returns  # noqa: E402
from check_custom_envs import returns_toy  # noqa: E402
from custom_envs import LAYOUT_REWARDS, LAYOUTS, REWARD_TYPES, TOY_A, TOY_KINDS, TOY_T, TOY_VARIANTS, toy_name  # noqa: E402

pd.set_option("display.width", 200)


def julia_values(d):
    """(k_min, EPW, H) from the authors' Julia outputs; NaN while they are still being computed."""
    if not os.path.exists(os.path.join(d, "consolidated_gorp_bounds.json")):
        print(f"(Julia results missing for {os.path.basename(d)}: k_min, EPW, H left empty)", file=sys.stderr)
        return np.nan, np.nan, np.nan
    an = json.load(open(os.path.join(d, "consolidated_analyzed.json")))
    bo = json.load(open(os.path.join(d, "consolidated_gorp_bounds.json")))
    h = bo["effective_horizon"]
    return an["min_k"], an["epw"], (np.inf if h is None else float(h))


def main():
    rows = []
    custom = os.path.expanduser("~/data/custom")
    for layout in LAYOUTS:
        for rt in LAYOUT_REWARDS[layout]:
            task = f"MiniGrid-EHRCorridor{layout}-{rt}"
            d = os.path.join(custom, task + "-v0")
            z = np.load(os.path.join(d, "consolidated.npz"))
            tr, R = z["transitions"].astype(np.int64), z["rewards"].astype(np.float32)
            opt, _, p = returns(tr, R)
            k, epw, H = julia_values(d)
            rows.append(dict(task=task, family=f"corridor {rt.lower()}", size=layout, S=len(tr), A=tr.shape[1],
                             T=100, optimal_return=round(float(opt), 6), p_random_optimal=p,
                             k_min=k, EPW=epw, H=H))
    for variant in TOY_VARIANTS:
        jdir = {"fig2": "~/data/figure2", "fig2shuf": "~/data/figure2s"}[variant]
        for kind in TOY_KINDS:
            for T in TOY_T:
                task = toy_name(kind, T, variant)
                z = np.load(os.path.join("data", "custom_mdps", task, "consolidated.npz"))
                tr, R = z["transitions"].astype(np.int64), z["rewards"].astype(np.float64)
                opt, _, p = returns_toy(tr, R, T)
                k, epw, H = julia_values(os.path.expanduser(os.path.join(jdir, toy_name(kind, T))))
                fam = f"toy {kind}" + (" (shuffled)" if variant == "fig2shuf" else " (action 0)")
                rows.append(dict(task=task, family=fam, size=f"T={T}", S=len(tr), A=TOY_A, T=T,
                                 optimal_return=round(float(opt), 6), p_random_optimal=p, k_min=k, EPW=epw, H=H))
    t = pd.DataFrame(rows)
    with np.errstate(over="ignore"):
        t["pred_H"] = t["T"] ** 2 * t["A"].astype(float) ** t["H"]
        t["pred_EPW"] = t["T"] ** 2 * t["A"].astype(float) ** t["EPW"]
    t["pred_1/P"] = 1 / t["p_random_optimal"]
    t["pred_UCB"] = t["S"] * t["A"] * t["T"]
    t.to_csv("data/custom_mdps/summary.csv", index=False)

    show = t.drop(columns=["A"]).copy()
    for c in ["p_random_optimal", "pred_H", "pred_EPW", "pred_1/P", "pred_UCB"]:
        show[c] = show[c].map(lambda v: "inf" if not np.isfinite(v) else f"{v:.3g}")
    show["H"] = show["H"].map(lambda v: "inf" if not np.isfinite(v) else f"{v:.2f}")
    print("Claim 4: theory values for our own tasks (computed before training).")
    print("pred_X = sample complexity predicted by X (H, EPW: T^2 A^X; 1/P; UCB: S A T). A = 6 (corridor), 4 (toy).\n")
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
