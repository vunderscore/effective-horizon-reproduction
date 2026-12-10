"""Set A (Claim 3): the paper's Table 3a, recomputed with our own training runs.

Written on 28 Nov 2026, BEFORE the set-A runs, so the test is fixed in advance (see docs/claim3_authors_bonuses.md).

Pairs: each of the authors' shaped BRIDGE MDPs ("reward_shaping" rows of data/summary.csv) whose base MDP we have
unshaped runs for. 32 pairs from 13 base games:
  * shaped runs: results/shaping_bridge (set A, 30 MDPs) and results/shaping (*_c1, 2 MDPs already run at c = 1,
    which is exactly the authors' shaped MDP);
  * base runs:   results/reruns (12 tasks) and results/shaping (*_c0 = exactly the base MDP) for DoorKey-6x6 and
    LavaCrossingS9N1.
Sample complexity: rule R3 (the released code's rule, which reproduces the paper's numbers), median over 5 seeds,
min over 2 settings, cap 2M steps; R1 (greedy policy) as a check. Theory values (H, EPW, P) from data/summary.csv.

What is computed, per algorithm, as in the paper's Table 3a:
  * on pairs where base AND shaped are solved (the paper's filter): Spearman correlation between the predicted
    and the measured change (log of shaped / base steps), and the median ratio max(pred/meas, meas/pred);
    predictors: H (change = A^(H_shaped - H_base), since T is unchanged), EPW (A^(W_shaped - W_base)),
    1/P (P_base / P_shaped) and "no change" (1). 95% intervals by resampling base games (2,000 times, seed 0).
  * on ALL pairs, including the ones the paper's filter drops: direction scorecard (faster / about the same /
    slower / unsolved, 25% band), with the same rules as analysis/shaping_kinds_runs.py.
  * the same metrics on the dataset's own numbers for the same pairs, to compare our runs with the dataset.

Usage (from the repo root): python analysis/table3a_reruns.py > results/table3a_reruns/output.txt
Pairs whose shaped runs are not finished yet are listed as pending and left out.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

pd.set_option("display.width", 220)
RULES = ["R3", "R1"]
BAND = 0.25
B = 2000
PAPER = {"PPO": {"H": (0.48, 2.4), "EPW": (0.20, 2.1), "no change": (None, 1.3)},
         "DQN": {"H": (0.35, 12), "EPW": (0.70, 12), "no change": (None, 1.9)}}
# base MDPs whose unshaped runs live in results/shaping as c = 0 of a dose-response set
C0_BASE = {"MiniGrid-DoorKey-6x6-v0": "MiniGrid-DoorKey-6x6-OpenDoorsPickupShaped-v0_c0",
           "MiniGrid-LavaCrossingS9N1-v0": "MiniGrid-LavaCrossingS9N1-DistanceShaped-v0_c0"}
C1_DONE = {"MiniGrid-DoorKey-6x6-OpenDoorsPickupShaped-v0": "MiniGrid-DoorKey-6x6-OpenDoorsPickupShaped-v0_c1",
           "MiniGrid-LavaCrossingS9N1-DistanceShaped-v0": "MiniGrid-LavaCrossingS9N1-DistanceShaped-v0_c1"}


def read_agg(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["env", "algo"] + RULES)


def pairs():
    d = pd.read_csv("data/summary.csv", index_col=0)
    base = d[d.type == "base"].set_index("mdp_name")
    sh = d[d.type == "reward_shaping"].set_index("mdp_name")
    reruns = read_agg("results/reruns/aggregated.csv")
    shaping = read_agg("results/shaping/aggregated.csv")
    bridge = read_agg("results/shaping_bridge/aggregated.csv")
    # only MDPs with all 10 runs per algorithm (2 settings x 5 seeds) count; a half-finished MDP stays pending
    rs = "results/shaping_bridge/runs_scored.csv"
    if os.path.exists(rs) and len(bridge):
        n = pd.read_csv(rs).groupby(["env", "algo"]).size()
        bridge = bridge[[n.get((e, a_), 0) >= 10 for e, a_ in zip(bridge.env, bridge.algo)]]
    have_base = set(reruns.env) | set(C0_BASE)
    sh = sh[sh.base_mdp_name.isin(have_base)]

    def ours(env, algo, rule):
        for tab, name in [(reruns, env), (shaping, C0_BASE.get(env)), (shaping, C1_DONE.get(env)), (bridge, env)]:
            r = tab[(tab.env == name) & (tab.algo == algo)]
            if len(r):
                return float(r[rule].iloc[0])
        return np.nan  # not run yet

    rows = []
    for name, s in sh.iterrows():
        b = base.loc[s.base_mdp_name]
        row = dict(shaped=name.replace("MiniGrid-", "").replace("-v0", ""),
                   game=s.base_mdp_name.replace("MiniGrid-", "").replace("-v0", ""),
                   A=float(s.num_actions), H_b=b.effective_horizon, H_s=s.effective_horizon,
                   W_b=float(b.epw), W_s=float(s.epw),
                   P_b=b.reward_optimal_probability, P_s=s.reward_optimal_probability)
        for algo in ["PPO", "DQN"]:
            for rule in RULES:
                row[f"{algo}_{rule}_b"] = ours(s.base_mdp_name, algo, rule)
                row[f"{algo}_{rule}_s"] = ours(name, algo, rule)
            row[f"{algo}_ds_b"] = b[f"sample_complexity_{algo.lower()}"]
            row[f"{algo}_ds_s"] = s[f"sample_complexity_{algo.lower()}"]
        rows.append(row)
    p = pd.DataFrame(rows).sort_values(["game", "shaped"]).reset_index(drop=True)
    with np.errstate(over="ignore", invalid="ignore"):
        p["pred_H"] = p.A ** (p.H_s - p.H_b)
        p["pred_EPW"] = p.A ** (p.W_s - p.W_b)
        p["pred_1/P"] = p.P_b / p.P_s
    p["pred_no change"] = 1.0
    return p


PREDICTORS = ["H", "EPW", "1/P", "no change"]


def table3a(p, b_col, s_col, rng):
    """Paper-style metrics on pairs solved with and without shaping."""
    q = p[np.isfinite(p[b_col]) & np.isfinite(p[s_col])].copy()
    q = q[np.isfinite(q.pred_H)]  # H = inf has no ratio; such pairs are counted in the scorecard instead
    meas = np.log(q[s_col] / q[b_col]).values
    groups = [np.where(q.game.values == g)[0] for g in q.game.unique()]
    out = []
    for name in PREDICTORS:
        pred = np.log(q[f"pred_{name}"].values.astype(float))
        rho = spearmanr(pred, meas).correlation if np.std(pred) > 0 else np.nan
        mr = np.median(np.exp(np.abs(pred - meas)))
        bs_r, bs_m = [], []
        for _ in range(B):
            i = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
            if np.std(pred[i]) > 0 and np.std(meas[i]) > 0:
                bs_r.append(spearmanr(pred[i], meas[i]).correlation)
            bs_m.append(np.median(np.exp(np.abs(pred[i] - meas[i]))))
        ci = lambda v: f"[{np.nanpercentile(v, 2.5):+.2f}, {np.nanpercentile(v, 97.5):+.2f}]" if len(v) else ""  # noqa: E731
        out.append([name, rho, ci(bs_r), mr, ci(bs_m).replace("+", "")])
    df = pd.DataFrame(out, columns=["Predictor", "Spearman", "95% interval", "Median ratio", "95% interval "])
    return df, len(q), q.game.nunique()


def sign(x, tol):
    return 0 if abs(x) <= tol else int(np.sign(x))


def direction(pred_ratio, b, s):
    """1 if the predictor gets faster / same / slower / unsolved right (rules of analysis/shaping_kinds_runs.py)."""
    if not np.isfinite(b) and not np.isfinite(s):
        return np.nan  # unsolved with and without shaping: no direction to get right, unless predicted unsolved
    m = 2 if not np.isfinite(s) else (-1 if not np.isfinite(b) else sign(np.log(s / b), np.log1p(BAND)))
    pr = 2 if not np.isfinite(pred_ratio) else sign(np.log(pred_ratio), np.log1p(BAND))
    return float(pr == m or (pr == 1 and m == 2))


def main():
    p = pairs()
    rng = np.random.default_rng(0)
    print(f"Pairs (shaped MDP + its base): {len(p)} from {p.game.nunique()} base games.")
    pending = p[p.PPO_R3_s.isna() | p.DQN_R3_s.isna()]
    print(f"Shaped runs not finished yet (left out below): {len(pending)}"
          + (": " + ", ".join(pending.shaped) if len(pending) else ""))
    print("Paper Table 3a: PPO H 0.48 / 2.4, EPW 0.20 / 2.1, no change 1.3; DQN H 0.35 / 12, EPW 0.70 / 12, "
          "no change 1.9 (Spearman / median ratio).\n")

    show = p[["shaped", "A", "H_b", "H_s", "W_b", "W_s"]].copy()
    for algo in ["PPO", "DQN"]:
        show[f"{algo} base"] = p[f"{algo}_R3_b"]
        show[f"{algo} shaped"] = p[f"{algo}_R3_s"]
        show[f"{algo} ratio"] = p[f"{algo}_R3_s"] / p[f"{algo}_R3_b"]
    fmt = lambda v: "" if pd.isna(v) else ("not by 2M" if v == np.inf else f"{v:.3g}")  # noqa: E731
    print("===== Per pair (rule R3; ratio = shaped / base steps, below 1 = shaping helps)")
    print(show.to_string(index=False, formatters={c: fmt for c in show.columns if c not in ["shaped"]}))

    done = p.dropna(subset=["PPO_R3_s", "DQN_R3_s"])
    for algo in ["PPO", "DQN"]:
        for src, b_col, s_col in [("our runs, R3", f"{algo}_R3_b", f"{algo}_R3_s"),
                                  ("our runs, R1 (greedy policy)", f"{algo}_R1_b", f"{algo}_R1_s"),
                                  ("dataset, same pairs", f"{algo}_ds_b", f"{algo}_ds_s")]:
            if done.empty:
                continue
            solved = np.isfinite(done[b_col]) & np.isfinite(done[s_col]) & np.isfinite(done.pred_H)
            if solved.sum() < 3:
                print(f"\n===== {algo}, {src}: only {int(solved.sum())} pairs solved with and without shaping; "
                      "too few for correlations")
                continue
            df, n, ng = table3a(done, b_col, s_col, rng)
            print(f"\n===== {algo}, {src}: pairs solved with and without shaping, finite H: n = {n} ({ng} games)")
            print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        b, s = done[f"{algo}_R3_b"], done[f"{algo}_R3_s"]
        print(f"\n{algo} pairs the paper's filter drops: shaping rescues {int((~np.isfinite(b) & np.isfinite(s)).sum())}, "
              f"breaks {int((np.isfinite(b) & ~np.isfinite(s)).sum())}, unsolved both {int((~np.isfinite(b) & ~np.isfinite(s)).sum())}")
        score = {}
        for name in ["H", "EPW", "1/P"]:
            r = [direction(pr, bb, ss) for pr, bb, ss in zip(done[f"pred_{name}"], b, s)]
            r = [x for x in r if not np.isnan(x)]
            score[name] = f"{int(sum(r))} of {len(r)}"
        print(f"{algo} direction right (faster / same / slower / unsolved, 25% band, all pairs): "
              + ", ".join(f"{k} {v}" for k, v in score.items()))


if __name__ == "__main__":
    main()
