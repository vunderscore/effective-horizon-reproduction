"""Optional follow-up tests (run 19-20 Nov 2026; predictions written before the runs):

1. Claim 3 "bumps" sweep: DoorKey-6x6, ideal potential-based bonus plus the same noise pattern at sd 0 / 0.01 /
   0.03 / 0.05 / 0.1, DQN (PPO shown where it exists). Prediction (docs/why_findings.md): DQN keeps solving while
   the bumps are smaller than the per-step rise (sd 0.01) and starts failing between 0.01 and 0.03.
2. Claim 4 trap distance: corridor M with the decoy 2 / 5 / 8 cells behind the start, Trap vs Sparse on the same
   layout. Prediction (docs/claim4_custom_tasks.md): the decoy's effect shrinks as random play reaches it less often
   (46% / 15% / 3%); H says impossible at every distance.

Numbers: rule R3, median over 5 seeds, best of 2 settings, with 95% seed-bootstrap intervals
(analysis/seed_bootstrap.Boot: 2,000 resamples, rng 0).

Usage (from the repo root): python analysis/optional_tests.py > results/optional_tests/output.txt
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from seed_bootstrap import Boot, ci_str, ratio  # noqa: E402
from shaping_kinds_theory import BUMPS, theory  # noqa: E402

DK = "MiniGrid-DoorKey-6x6-v0"


def unsolved(bs, env, algo):
    r = bs.runs[(bs.runs.env == env) & (bs.runs.algo == algo)]
    return f"{int((~np.isfinite(r.R3)).sum())}/{len(r)}"


def bumps():
    bs = Boot("results/shaping/runs_scored.csv")
    th = theory(extra=BUMPS)
    th = th[th.game == "MiniGrid-DoorKey-6x6"].set_index("shaping")
    print("===== 1. Bumps sweep (Claim 3): DoorKey-6x6, ideal bonus + noise of size sd")
    print("Typical bump between neighbouring positions = sd x sqrt(2); true per-step rise = 0.029.\n")
    print(f"{'sd':>5s} {'bump':>6s} {'H':>6s} {'EPW':>4s}   {'DQN steps [95%]':32s} {'unsolved':>9s}   ratio to sd 0 [95%]")
    p0, s0 = bs.get(f"{DK}_pbrs_true", "DQN")
    for sd, kind in [(0, "pbrs_true"), (0.01, "pbrs_noisy001"), (0.03, "pbrs_noisy003"), (0.05, "pbrs_noisy005"),
                     (0.1, "pbrs_noisy")]:
        p, s = bs.get(f"{DK}_{kind}", "DQN")
        h = th.loc[kind, "H"]
        print(f"{sd:5.2f} {sd * np.sqrt(2):6.3f} {'inf' if not np.isfinite(h) else f'{h:.2f}':>6s} "
              f"{int(th.loc[kind, 'epw']):4d}   {ci_str(p, s):32s} {unsolved(bs, f'{DK}_{kind}', 'DQN'):>9s}   "
              f"{ci_str(p / p0, ratio(s, s0)) if kind != 'pbrs_true' else ''}")


def trap_distance():
    bs = Boot("results/custom/runs_scored.csv")
    t = pd.read_csv("data/custom_mdps/summary.csv").set_index("task")
    print("\n===== 2. Trap distance (Claim 4): corridor M, decoy k cells behind the start")
    print("Random play reaches the decoy in 46% / 15% / 3% of games for k = 2 / 5 / 8 "
          "(results/custom_envs/trap_distance_random.txt).\n")
    for k, layout in [(2, "M"), (5, "Md5"), (8, "Md8")]:
        sp, tr = f"MiniGrid-EHRCorridor{layout}-Sparse", f"MiniGrid-EHRCorridor{layout}-Trap"
        h = t.loc[tr, "H"]
        print(f"  k = {k}: H Trap {'inf' if not np.isfinite(h) else f'{h:.2f}'} / Sparse {t.loc[sp, 'H']:.2f}")
        for algo in ["PPO", "DQN"]:
            ps, ss = bs.get(sp + "-v0", algo)
            pt, st = bs.get(tr + "-v0", algo)
            print(f"     {algo}: Sparse {ci_str(ps, ss):26s} ({unsolved(bs, sp + '-v0', algo)} unsolved)   "
                  f"Trap {ci_str(pt, st):26s} ({unsolved(bs, tr + '-v0', algo)} unsolved)   "
                  f"Trap / Sparse {ci_str(pt / ps, ratio(st, ss))}")


if __name__ == "__main__":
    bumps()
    trap_distance()
