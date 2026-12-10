"""Claim 3, step 4: theory values (k_min, EPW, H with k = 1, authors' Julia code) for the shaping-kind MDPs,
next to the unshaped MDP and the authors' own shaped MDP (dataset values).

Usage (from the repo root, after build_shaping_kinds.py and run_scaled_shaping_julia.sh ~/data/kinds):
    python analysis/shaping_kinds_theory.py > results/shaping_kinds/theory.txt
"""
import json
import os

import numpy as np
import pandas as pd

KINDS = ["pbrs_true", "pbrs_line", "pbrs_noisy", "step_penalty"]
BUMPS = ["pbrs_noisy001", "pbrs_noisy003", "pbrs_noisy005"]  # bumps sweep (19 Nov 2026), DoorKey-6x6 only
REF = {"MiniGrid-DoorKey-6x6": "OpenDoorsPickupShaped", "MiniGrid-LavaCrossingS9N1": "DistanceShaped"}


def theory(scaled=os.path.expanduser("~/data/kinds"), extra=()):
    if not os.path.isdir(scaled):
        raise SystemExit(f"Theory values need the built bonus-kind MDPs in {scaled} "
                         "(README, Claim 3: build_shaping_kinds.py, then run_scaled_shaping_julia.sh).")
    ds = pd.read_csv("data/summary.csv").set_index("mdp_name")
    rows = []
    for game, authors in REF.items():
        for label, name in [("none", f"{game}-v0"), (f"authors ({authors})", f"{game}-{authors}-v0")]:
            r = ds.loc[name]
            rows.append(dict(game=game, shaping=label, k_min=r.k_min, epw=r.epw, H=r.effective_horizon))
        for kind in list(KINDS) + list(extra):
            d = os.path.join(scaled, f"{game}-{kind}")
            if kind in BUMPS and "DoorKey" not in game:
                continue
            fa, fb = os.path.join(d, "consolidated_analyzed.json"), os.path.join(d, "consolidated_gorp_bounds.json")
            if not (os.path.exists(fa) and os.path.exists(fb)):
                rows.append(dict(game=game, shaping=kind, k_min=np.nan, epw=np.nan, H=np.nan))
                continue
            an, bo = json.load(open(fa)), json.load(open(fb))
            h = bo["effective_horizon"]
            rows.append(dict(game=game, shaping=kind, k_min=an["min_k"], epw=an["epw"],
                             H=np.inf if h is None else float(h)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(theory().to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    b = theory(extra=BUMPS)
    b = b[(b.game == "MiniGrid-DoorKey-6x6") & b.shaping.isin(["pbrs_true", "pbrs_noisy"] + BUMPS)]
    print("\nBumps sweep (DoorKey-6x6): ideal potential plus the same noise pattern at sd 0, 0.01, 0.03, 0.05, 0.1")
    print(b.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
