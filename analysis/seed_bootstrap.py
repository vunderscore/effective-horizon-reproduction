"""Uncertainty for Claims 3 and 4: how much do our numbers move if the 5 seeds had come out differently?

Seed bootstrap: for every (task, algorithm, setting), redraw the 5 seeds with replacement and recompute the
reported number exactly as everywhere else (rule R3, median over seeds, min over the 2 settings). 2,000 resamples,
np.random.default_rng(0). Two tasks in a comparison are resampled independently. 95% intervals are the 2.5% and
97.5% quantiles; "inf" in an interval means that, in more than 2.5% of resamples, the median seed is unsolved.

What this covers: run-to-run (seed) noise only. It does not cover the choice of tasks, which for Claims 3 and 4 we
designed ourselves rather than sampled.

Outputs (results/uncertainty/output.txt):
  Claim 3, dose-response   steps per strength c, and the ratio to c = 0
  Claim 3, shaping kinds   ratio to "no shaping"; how often the measured direction label comes out the same;
                           the direction scorecard (H / EPW / 1/P) as an interval
  Claim 4                  ratio for each planned comparison; direction scorecard; rank correlations over the
                           18 main tasks (corridors + shuffled toys), and 1/P minus H

Usage (from the repo root; needs ~/data/kinds and ~/data/scaled for the Claim 3 theory values):
    python analysis/seed_bootstrap.py > results/uncertainty/output.txt
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from custom_runs import PREDICTORS as C4_PRED  # noqa: E402
from custom_runs import direction as c4_direction  # noqa: E402
from custom_runs import pairs as c4_pairs  # noqa: E402
from shaping_kinds_runs import BAND, REF, SHORT, measured, run_dirs  # noqa: E402
from table2 import metrics  # noqa: E402

B, RULE = 2000, "R3"
warnings.filterwarnings("ignore")
CODE = {"faster": -1, "same": 0, "slower": 1, "unsolved": 2, "easier": -1, "harder": 1}


class Boot:
    """Bootstrap distribution of the aggregated R3 number for any (env, algo) in a runs_scored.csv."""

    def __init__(self, path, seed=0):
        self.runs = pd.read_csv(path)
        self.rng = np.random.default_rng(seed)
        self.cache = {}

    def get(self, env, algo):
        key = (env, algo)
        if key not in self.cache:
            r = self.runs[(self.runs.env == env) & (self.runs.algo == algo)]
            if r.empty:
                raise KeyError(f"no runs for {env} {algo}")
            per_setting, point = [], []
            for _, g in r.groupby("setting"):
                v = g[RULE].values.astype(float)
                idx = self.rng.integers(0, len(v), size=(B, len(v)))
                per_setting.append(np.median(v[idx], axis=1))
                point.append(np.median(v))
            self.cache[key] = (min(point), np.min(np.vstack(per_setting), axis=0))
        return self.cache[key]


def q(x):
    """95% interval of a sample that may contain inf (no interpolation across inf)."""
    x = np.sort(np.asarray(x, float))
    return x[int(0.025 * (len(x) - 1))], x[int(np.ceil(0.975 * (len(x) - 1)))]


def f(v):
    if np.isnan(v):
        return "n/a"
    if not np.isfinite(v):
        return "inf"
    if v == 0:
        return "0"
    return f"{v / 1e3:.0f}k" if v >= 1e4 else f"{v:.3g}"


def ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(np.isinf(a) & np.isinf(b), np.nan, a / b)
    return r


def ci_str(point, sample):
    lo, hi = q(sample[~np.isnan(sample)]) if np.any(~np.isnan(sample)) else (np.nan, np.nan)
    return f"{f(point)} [{f(lo)}, {f(hi)}]"


def claim3(bs):
    print("################ CLAIM 3")
    print("\n===== Dose-response: steps to solve (R3) [95% seed interval], and ratio to c = 0")
    games = {"MiniGrid-DoorKey-6x6": ("OpenDoorsPickupShaped", [-1, 0, 0.5, 1, 2]),
             "MiniGrid-LavaCrossingS9N1": ("DistanceShaped", [0, 0.5, 1, 2])}
    for game, (sh, cs) in games.items():
        for algo in ["PPO", "DQN"]:
            p0, s0 = bs.get(f"{game}-{sh}-v0_c0", algo)
            cells = []
            for c in cs:
                p, s = bs.get(f"{game}-{sh}-v0_c{c:g}", algo)
                cells.append(f"c={c:g}: {ci_str(p, s)}" + ("" if c == 0 else f", ratio {ci_str(p / p0, ratio(s, s0))}"))
            print(f"  {SHORT[game]} {algo}")
            for cell in cells:
                print(f"     {cell}")

    print("\n===== Shaping kinds: ratio to no shaping [95% interval]; share of resamples with the reported direction")
    kt = pd.read_csv("results/shaping_kinds/runs_table.csv")
    rights = {c: np.zeros(B, int) for c in ["H", "EPW", "inv_p_random"]}
    for game in REF:
        for algo in ["PPO", "DQN"]:
            dirs = run_dirs(game)
            p0, s0 = bs.get(dirs["none"], algo)
            print(f"  {SHORT[game]} {algo} (none: {ci_str(p0, s0)})")
            for kind, env in dirs.items():
                if kind == "none":
                    continue
                p, s = bs.get(env, algo)
                m_point = measured(p, p0, BAND)
                m_boot = np.array([measured(a, b, BAND) for a, b in zip(s, s0)])
                same = np.mean(m_boot == m_point)
                row = kt[(kt.game == SHORT[game]) & (kt.algo == algo) & (kt.shaping == kind)].iloc[0]
                for c in rights:
                    pc = CODE[row[f"{c} says"]]
                    rights[c] += (m_boot == pc) | ((pc == 1) & (m_boot == 2))
                print(f"     {kind:13s} ratio {ci_str(p / p0, ratio(s, s0)):28s} measured '{['faster', 'same', 'slower', 'unsolved'][m_point + 1]}' "
                      f"in {same:.0%} of resamples")
    print("  Direction scorecard over the 20 cases, point [95% interval]:")
    pts = {"H": 7, "EPW": 5, "inv_p_random": 5}
    for c, v in rights.items():
        lo, hi = q(v)
        print(f"     {c:13s} {pts[c]}/20 [{lo:.0f}, {hi:.0f}]")


def claim4(bs):
    print("\n################ CLAIM 4 (main set: 9 corridors + 9 shuffled toys)")
    t = pd.read_csv("data/custom_mdps/summary.csv").set_index("task")
    main = [i for i in t.index if i.startswith("MiniGrid-EHRCorridor") and "Md" not in i] + \
           [i for i in t.index if i.startswith("fig2shuf_")]
    t = t.loc[main]
    env = {i: (i if i.startswith("MiniGrid") else f"EHR/{i}") + "-v0" for i in main}
    print("\n===== Planned comparisons: measured ratio of steps [95% seed interval]")
    rights = {(algo, n): np.zeros(B, int) for algo in ["PPO", "DQN"] for n in C4_PRED}
    for label, x, y in c4_pairs(t):
        line = f"  {label:26s}"
        for algo in ["PPO", "DQN"]:
            px, sx = bs.get(env[x], algo)
            py, sy = bs.get(env[y], algo)
            line += f"  {algo} {ci_str(px / py if np.isfinite(py) or np.isfinite(px) else np.nan, ratio(sx, sy)):30s}"
            m_boot = np.array([c4_direction(a, b) for a, b in zip(sx, sy)])
            for n, col in C4_PRED.items():
                pc = c4_direction(t.loc[x, col], t.loc[y, col])
                rights[(algo, n)] += (m_boot == pc) | ((pc == 1) & (m_boot == 2))
        print(line)
    print("  Direction scorecard over the 12 comparisons, 95% interval:")
    for algo in ["PPO", "DQN"]:
        print(f"     {algo}: " + ", ".join(f"{n} [{q(rights[(algo, n)])[0]:.0f}, {q(rights[(algo, n)])[1]:.0f}]"
                                         for n in C4_PRED))

    print("\n===== Rank correlation (Spearman, solved tasks) over the 18 main tasks, point [95% seed interval]")
    for algo in ["PPO", "DQN"]:
        pts = np.array([bs.get(env[i], algo)[0] for i in main])
        samp = np.vstack([bs.get(env[i], algo)[1] for i in main])  # (tasks, B)
        res = {}
        for n in ["H", "EPW", "1/P"]:
            col = C4_PRED[n]
            res[n] = (metrics(t[col].values, pts)[0],
                      np.array([metrics(t[col].values, samp[:, b])[0] for b in range(B)]))
        line = ", ".join(f"{n} {res[n][0]:+.2f} [{q(res[n][1])[0]:+.2f}, {q(res[n][1])[1]:+.2f}]" for n in res)
        d = res["1/P"][1] - res["H"][1]
        print(f"  {algo}: {line};  1/P minus H {res['1/P'][0] - res['H'][0]:+.2f} [{q(d)[0]:+.2f}, {q(d)[1]:+.2f}]")


def main():
    print(f"Seed bootstrap, {B} resamples, rule {RULE}. Intervals: 95%, seed noise only.\n")
    claim3(Boot("results/shaping/runs_scored.csv"))
    claim4(Boot("results/custom/runs_scored.csv"))


if __name__ == "__main__":
    main()
