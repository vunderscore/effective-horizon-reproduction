"""Claim 3, set A: is H's lead in the direction scorecard more than chance?

Added 13 Dec 2026, after the runs. The comparison itself was fixed before them: prediction 1 in
docs/claim3_authors_bonuses.md counts "H beats EPW and 1/P on direction" as part of "the paper holds for PPO".
This script adds the uncertainty that results/table3a_reruns/output.txt does not give for those counts.

Same 32 pairs and the same direction rule as analysis/table3a_reruns.py (imported, not copied): per pair, is the
predicted direction (faster / same / slower / unsolved, 25% band; "slower" also counts when the shaped run is
unsolved) right?
Predictors: H, EPW, 1/P, and three constant guesses that need no theory: always "same" (= no change), always
"faster", always "slower". The best constant is chosen after seeing the data, which favours the baseline.

Tests of H minus X, in pairs right:
  * 95% interval from resampling base games (the pairs of one game are not independent), 10,000 resamples,
    seed 0, as a difference in the share of pairs right;
  * exact sign-flip test over games: if H and X are equally good, the sign of each game's difference is a coin
    flip, so all 2^G sign patterns are equally likely (G = number of games with a usable pair);
  * McNemar's exact test on the discordant pairs, which ignores games (for reference only).
Rule R3 (the released code's rule) is the main result; R1 (greedy policy) is a check.

Usage (from the repo root): python analysis/claim3_direction_test.py > results/table3a_reruns/direction_test.txt
"""
import itertools
import os
import sys

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(__file__))
from table3a_reruns import BAND, direction, pairs  # noqa: E402

B = 10_000
CONSTANTS = {"always same": 1.0, "always faster": 0.5, "always slower": 2.0}
THEORY = ["H", "EPW", "1/P"]


def outcome(b, s):
    """Measured category of one pair, as in table3a_reruns.direction."""
    if not np.isfinite(b) and not np.isfinite(s):
        return "unsolved both"
    if not np.isfinite(s):
        return "unsolved shaped"
    if not np.isfinite(b):
        return "rescued (faster)"
    x = np.log(s / b)
    return "same" if abs(x) <= np.log1p(BAND) else ("slower" if x > 0 else "faster")


def right(p, algo, rule, name):
    b, s = p[f"{algo}_{rule}_b"].values, p[f"{algo}_{rule}_s"].values
    pred = p[f"pred_{name}"].values if name in THEORY else np.full(len(p), CONSTANTS[name])
    return np.array([direction(pr, bb, ss) for pr, bb, ss in zip(pred, b, s)])


def sign_flip_p(d_games):
    """Exact two-sided and one-sided (H better) p-values of sum(d) under random signs per game."""
    d = np.asarray(d_games, float)
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=len(d))))
    null = signs @ d
    obs = d.sum()
    return np.mean(np.abs(null) >= abs(obs) - 1e-9), np.mean(null >= obs - 1e-9)


def compare(r_h, r_x, games, rng):
    keep = ~np.isnan(r_h)
    r_h, r_x, g = r_h[keep], r_x[keep], games[keep]
    diff = r_h - r_x
    ug = np.unique(g)
    idx = [np.where(g == u)[0] for u in ug]
    d_games = [diff[i].sum() for i in idx]
    boot = []
    for _ in range(B):
        i = np.concatenate([idx[j] for j in rng.integers(0, len(idx), len(idx))])
        boot.append(diff[i].mean())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p2, p1 = sign_flip_p(d_games)
    nb, nc = int((diff > 0).sum()), int((diff < 0).sum())
    mcn = binomtest(nb, nb + nc, 0.5).pvalue if nb + nc else 1.0
    return dict(d=int(diff.sum()), n=len(diff), share=diff.mean(), lo=lo, hi=hi, p2=p2, p1=p1,
                h_only=nb, x_only=nc, mcnemar=mcn, games=len(ug))


def main():
    p = pairs()
    p = p.dropna(subset=["PPO_R3_s", "DQN_R3_s"])
    games = p.game.values
    rng = np.random.default_rng(0)
    print(f"Pairs: {len(p)} from {p.game.nunique()} base games (as in results/table3a_reruns/output.txt).")
    print(f"Direction rule: faster / same / slower / unsolved, {BAND:.0%} band; resampling: {B:,} draws of whole games.\n")
    for rule in ["R3", "R1"]:
        for algo in ["PPO", "DQN"]:
            b, s = p[f"{algo}_{rule}_b"].values, p[f"{algo}_{rule}_s"].values
            cats = [outcome(bb, ss) for bb, ss in zip(b, s)]
            counts = {c: cats.count(c) for c in ["faster", "rescued (faster)", "same", "slower", "unsolved shaped",
                                                  "unsolved both"] if cats.count(c)}
            r = {name: right(p, algo, rule, name) for name in THEORY + list(CONSTANTS)}
            n = int((~np.isnan(r["H"])).sum())
            tag = "main" if rule == "R3" else "check"
            print(f"===== {algo}, rule {rule} ({tag}): {n} pairs with a direction to get right")
            print("  measured: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
            print("  pairs right: " + ", ".join(f"{k} {int(np.nansum(v))}" for k, v in r.items()))
            best_const = max(CONSTANTS, key=lambda k: np.nansum(r[k]))
            print(f"  H minus ...          diff   share [95% interval, by game]   H-only/other-only   "
                  f"sign-flip p (2-sided / H better)   McNemar p")
            for other in ["EPW", "1/P", "always same", best_const] if best_const != "always same" else \
                    ["EPW", "1/P", "always same"]:
                c = compare(r["H"], r[other], games, rng)
                label = other + (" (best constant)" if other == best_const else "")
                print(f"  {label:26s} {c['d']:+3d}/{c['n']}  {c['share']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]"
                      f"             {c['h_only']:2d} / {c['x_only']:<2d}             "
                      f"{c['p2']:.3f} / {c['p1']:.3f}                  {c['mcnemar']:.3f}")
            print()
    print("Reading: a sign-flip p below 0.05 means a lead this large would be unlikely if H and the other predictor")
    print("were equally good at calling the direction. The one-sided value tests the direction fixed in advance")
    print("(prediction 1: H beats EPW and 1/P); the comparison with the constant guesses was added afterwards.")


if __name__ == "__main__":
    main()
