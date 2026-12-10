"""Three checks that need no training (planning step 1 in the proposal).

  A. Does the effective horizon (EH) beat simple, theory-free features of the MDP?
  B. Is "EH beats EPW" (Table 2) robust to evaluation choices?
     - bootstrap that resamples whole games instead of single MDPs
     - dropping MDPs a random policy already solves
     - per benchmark (Atari / Procgen / MiniGrid)
     - partial correlation controlling for horizon T and number of actions A
  C. Table 3a (reward shaping) recomputed from the dataset, with CIs and a "no change" predictor.

Each check is run on two sources of PPO/DQN sample complexities:
  paper   = Table G.4 of the paper (arXiv v3), EH bound as printed in G.4
  dataset = BRIDGE summary.csv (v1.1), EH bound from the dataset (= Table G.3)

Run from the repository root:
    python analysis/zero_compute_checks.py > results/zero_compute_checks/output.txt
"""
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))
from load import load  # noqa: E402
from table2 import bounds, metrics  # noqa: E402

B = 2000  # bootstrap resamples
rng = np.random.default_rng(0)
fin = np.isfinite
pd.set_option("display.width", 200)

SOURCES = {
    "paper": ({"PPO": "ppo", "DQN": "dqn"}, "eh_bound"),
    "dataset": ({"PPO": "sample_complexity_ppo", "DQN": "sample_complexity_dqn"}, "eh_bound_csv"),
}


def game(row):
    """Cluster key: the underlying game, so that e.g. Breakout10 ... Breakout200 count as one."""
    n, o = row.mdp_name, row.origin
    if o == "atari":
        return "atari:" + re.match(r"(.+)_\d+_fs\d+$", n).group(1)
    if o == "procgen":
        return "procgen:" + n.split("_")[0]
    tok = n.replace("MiniGrid-", "").split("-")[0]
    return "minigrid:" + re.sub(r"(S\d.*|\d.*)$", "", tok)


m = load()
m = m[m._merge == "both"].reset_index(drop=True)
m["game"] = m.apply(game, axis=1)
m["p_rand"] = m.reward_optimal_probability  # P(one uniformly random episode gets the optimal return)

print(f"MDPs: {len(m)}; games (clusters): {m.game.nunique()}; "
      f"largest clusters: {m.game.value_counts().head(5).to_dict()}\n")


def features(m, eh_col):
    """Predictors, all oriented so that larger = predicted harder (as for a bound)."""
    T, A, S = m.horizon.astype(float), m.num_actions.astype(float), m.num_states_consolidated.astype(float)
    b = bounds(m, eh_col)
    return {
        "Effective horizon bound (T^2 A^H)": b["Effective horizon"],
        "EPW bound (T^2 A^W)": b["EPW"],
        "H alone": 10 ** m.effective_horizon,
        "T^2 alone": T**2,
        "Horizon T": 10**T,
        "Actions A": 10**A,
        "States S": S,
        "Min k (k-QVI)": 10 ** m.k_min.astype(float),
        "1 / P(random episode optimal)": 1 / m.p_rand,
    }


def rho_auc(pred, emp):
    r = metrics(pred, emp)
    return r[0], r[2]


def boot_diff(pred1, pred2, emp, groups=None, stat=0):
    """95% CI of metric(pred1) - metric(pred2); stat 0 = Spearman, 2 = AUROC.
    groups=None resamples MDPs; otherwise resamples whole groups (games)."""
    pred1, pred2, emp = map(np.asarray, (pred1, pred2, emp))
    if groups is None:
        idx = [np.array([i]) for i in range(len(emp))]
    else:
        g = np.asarray(groups)
        idx = [np.where(g == u)[0] for u in np.unique(g)]
    out = []
    for _ in range(B):
        i = np.concatenate([idx[j] for j in rng.integers(0, len(idx), len(idx))])
        out.append(metrics(pred1[i], emp[i])[stat] - metrics(pred2[i], emp[i])[stat])
    lo, hi = np.percentile(out, [2.5, 97.5])
    return f"[{lo:+.2f}, {hi:+.2f}]"


def partial_spearman(x, y, controls):
    """Spearman correlation of x and y after removing (by linear regression on ranks) the controls."""
    from scipy.stats import rankdata
    R = lambda v: rankdata(v)  # noqa: E731
    Z = np.column_stack([np.ones(len(x))] + [R(c) for c in controls])
    res = lambda v: R(v) - Z @ np.linalg.lstsq(Z, R(v), rcond=None)[0]  # noqa: E731
    return np.corrcoef(res(x), res(y))[0, 1]


# ---------------------------------------------------------------------------------------------
print("=" * 100)
print("A. Does the effective horizon beat simple features?  (Spearman over solved MDPs, AUROC for 'solved in 5M')")
print("=" * 100)
for src, (cols, eh) in SOURCES.items():
    feats = features(m, eh)
    rows = []
    for name, f in feats.items():
        r = [name]
        for alg, col in cols.items():
            r += list(rho_auc(f, m[col]))
        rows.append(r)
    df = pd.DataFrame(rows, columns=["Predictor", "PPO rho", "PPO AUROC", "DQN rho", "DQN AUROC"])
    print(f"\n[{src}]")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    for alg, col in cols.items():
        print(f"  {alg}: EH bound minus '1/P(random optimal)', Spearman diff, game-clustered 95% CI "
              f"{boot_diff(feats['Effective horizon bound (T^2 A^H)'], feats['1 / P(random episode optimal)'], m[col], m.game)}; "
              f"AUROC diff {boot_diff(feats['Effective horizon bound (T^2 A^H)'], feats['1 / P(random episode optimal)'], m[col], m.game, stat=2)}")

# ---------------------------------------------------------------------------------------------
print("\n" + "=" * 100)
print("B. Is 'effective horizon beats EPW' robust?  95% CI of (EH - EPW) Spearman difference")
print("=" * 100)
for src, (cols, eh) in SOURCES.items():
    b = bounds(m, eh)
    print(f"\n[{src}]")
    for alg, col in cols.items():
        e, h, w = m[col].values, b["Effective horizon"].values, b["EPW"].values
        print(f"  {alg}: resample MDPs {boot_diff(h, w, e)} | resample games {boot_diff(h, w, e, m.game)}")
        for thr in [0.5, 0.1]:
            keep = (m.p_rand < thr).values
            print(f"       drop MDPs with P(random optimal) >= {thr} (n dropped = {(~keep).sum()}): "
                  f"rho EH {metrics(h[keep], e[keep])[0]:.2f} vs EPW {metrics(w[keep], e[keep])[0]:.2f}, "
                  f"game-clustered CI {boot_diff(h[keep], w[keep], e[keep], m.game.values[keep])}")
        T, A = m.horizon.astype(float).values, m.num_actions.astype(float).values
        s = fin(e)
        print(f"       partial Spearman controlling for T and A: "
              f"EH {partial_spearman(np.log(h[s]), np.log(e[s]), [T[s], A[s]]):.2f}, "
              f"EPW {partial_spearman(np.log(w[s]), np.log(e[s]), [T[s], A[s]]):.2f}")

print("\nPer benchmark (Spearman over solved MDPs; n = solved MDPs)")
for src, (cols, eh) in SOURCES.items():
    feats = features(m, eh)
    rows = []
    for o in ["atari", "procgen", "minigrid"]:
        sel = (m.origin == o).values
        for alg, col in cols.items():
            e = m[col].values[sel]
            r = [o, alg, int(fin(e).sum())]
            for k in ["Effective horizon bound (T^2 A^H)", "EPW bound (T^2 A^W)", "1 / P(random episode optimal)", "Horizon T"]:
                r.append(metrics(np.asarray(feats[k])[sel], e)[0])
            rows.append(r)
    df = pd.DataFrame(rows, columns=["Benchmark", "Alg", "n", "EH", "EPW", "1/P(rand opt)", "T"])
    print(f"\n[{src}]")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# ---------------------------------------------------------------------------------------------
print("\n" + "=" * 100)
print("C. Table 3a (reward shaping) recomputed from the dataset")
print("=" * 100)
d = pd.read_csv("data/summary.csv", index_col=0)
base = d[d.type == "base"].set_index("mdp_name")
sh = d[d.type == "reward_shaping"].copy()
sh = sh.join(base[["effective_horizon", "epw", "sample_complexity_ppo", "sample_complexity_dqn"]],
             on="base_mdp_name", rsuffix="_base")
A = sh.num_actions.astype(float)
sh["pred_eh"] = A ** (sh.effective_horizon - sh.effective_horizon_base)  # T is unchanged by shaping
sh["pred_epw"] = A ** (sh.epw - sh.epw_base).astype(float)
print(f"Shaped MDPs: {len(sh)} from {sh.base_mdp_name.nunique()} base MDPs")
print("Paper Table 3a: PPO  EH 0.48 / 2.4, EPW 0.20 / 2.1, no-change 0.00 / 1.3 (correl / median ratio)")
print("                DQN  EH 0.35 / 12,  EPW 0.70 / 12,  no-change 0.00 / 1.9")


def shaping_stats(df, col):
    emp = df[col] / df[col + "_base"]
    rows = []
    for name, pred in [("Effective horizon", df.pred_eh), ("EPW", df.pred_epw), ("No change (ratio 1)", pd.Series(1.0, index=df.index))]:
        lp, le = np.log(pred.values), np.log(emp.values)
        rho = spearmanr(lp, le).correlation if np.std(lp) > 0 else np.nan
        mr = np.median(np.exp(np.abs(lp - le)))
        # bootstrap over base MDPs (shaped variants of one base MDP are not independent)
        g = df.base_mdp_name.values
        groups = [np.where(g == u)[0] for u in np.unique(g)]
        bs_r, bs_m = [], []
        for _ in range(B):
            i = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
            if np.std(lp[i]) > 0:
                bs_r.append(spearmanr(lp[i], le[i]).correlation)
            bs_m.append(np.median(np.exp(np.abs(lp[i] - le[i]))))
        ci = lambda v: f"[{np.nanpercentile(v, 2.5):.2f}, {np.nanpercentile(v, 97.5):.2f}]" if len(v) else "-"  # noqa: E731
        rows.append([name, rho, ci(bs_r), mr, ci(bs_m)])
    return pd.DataFrame(rows, columns=["Predictor", "Spearman", "95% CI", "Median ratio", "95% CI "])


for alg, col in [("PPO", "sample_complexity_ppo"), ("DQN", "sample_complexity_dqn")]:
    both = fin(sh[col]) & fin(sh[col + "_base"])
    rescued = (~fin(sh[col + "_base"]) & fin(sh[col])).sum()
    broken = (fin(sh[col + "_base"]) & ~fin(sh[col])).sum()
    sub = sh[both]
    print(f"\n{alg}: solved with and without shaping n = {both.sum()} "
          f"(from {sub.base_mdp_name.nunique()} base MDPs); excluded by the paper's filter: "
          f"{rescued} rescued by shaping, {broken} broken by shaping, {(~fin(sh[col + '_base']) & ~fin(sh[col])).sum()} unsolved both")
    print(shaping_stats(sub, col).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    emp = sub[col] / sub[col + "_base"]
    agree = np.sign(np.log(sub.pred_eh)) == np.sign(np.log(emp))
    print(f"  EH predicts the direction (faster / slower) correctly for {agree.mean():.0%} "
          f"({(np.log(sub.pred_eh) != 0).sum()} with a nonzero prediction)")
    floor = (sub[col + "_base"] <= (1100 if alg == "PPO" else 10500)).sum()
    print(f"  base MDP already at the dataset's measurement floor ({'1,005' if alg == 'PPO' else '~10,400'} steps): {floor} of {len(sub)}")
