"""Claims 1 and 2a: Table 2 on our 12 MiniGrid reruns, under each success rule (R1-R4, R6-R8; see scripts/score_runs.py).

Compares, on the same 12 MDPs, the sample complexities from
  - the paper (Table G.4), the dataset (summary.csv), and
  - our reruns (results/reruns/aggregated.csv: median over 5 seeds, min over 2 settings) under each rule,
and asks whether the effective-horizon bound still predicts them better than the other bounds.

Every rerun solved every MDP, so AUROC / accuracy (which predict "solved") are not defined here;
we report Spearman correlation and median ratio, plus game-clustered bootstrap CIs.

Usage (from the repo root):
    python analysis/table2_reruns.py > results/table2_reruns/output.txt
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
rng = np.random.default_rng(0)
RULES = ["R1", "R2", "R3", "R4", "R6", "R7", "R8"]
RULE_NAMES = {"R1": "first optimal greedy eval", "R2": ">50% of an iteration's episodes optimal",
              "R3": "released code (median of last 100)", "R4": "3 optimal greedy evals in a row",
              "R6": "paper's text: R1 or R2, whichever first",
              "R7": "greedy eval on the 10k-step grid only",
              "R8": "released code: R3 or R7, whichever first"}
pd.set_option("display.width", 200)


def game(n):
    tok = n.replace("MiniGrid-", "").split("-")[0]
    return re.sub(r"(S\d.*|\d.*)$", "", tok)


def rho(b, e):
    b, e = np.asarray(b, float), np.asarray(e, float)
    ok = np.isfinite(e)
    return spearmanr(np.log10(b[ok]), np.log10(e[ok])).correlation


def ratio(b, e):
    b, e = np.asarray(b, float), np.asarray(e, float)
    ok = np.isfinite(e)
    return np.median(np.exp(np.abs(np.log(b[ok]) - np.log(e[ok]))))


def boot_ci(f, groups):
    """95% CI of f(index array), resampling whole games."""
    g = np.asarray(groups)
    idx = [np.where(g == u)[0] for u in np.unique(g)]
    out = []
    for _ in range(B):
        i = np.concatenate([idx[j] for j in rng.integers(0, len(idx), len(idx))])
        v = f(i)
        if np.isfinite(v):
            out.append(v)
    lo, hi = np.percentile(out, [2.5, 97.5])
    return f"[{lo:+.2f}, {hi:+.2f}]"


def main():
    agg = pd.read_csv("results/reruns/aggregated.csv")
    m = load()
    m = m[m._merge == "both"]
    m = m[m.mdp_name.isin(agg.env)].set_index("mdp_name").sort_index()
    m["game"] = [game(n) for n in m.index]
    print(f"MDPs: {len(m)}; games (bootstrap clusters): {m.game.nunique()}\n")

    # sample complexity columns: source x algorithm
    emp = {}
    for alg in ["PPO", "DQN"]:
        emp[("paper", alg)] = m[alg.lower()]
        emp[("dataset", alg)] = m[f"sample_complexity_{alg.lower()}"]
        a = agg[agg.algo == alg].set_index("env").reindex(m.index)
        for r in RULES:
            emp[(r, alg)] = a[r]
    sources = ["paper", "dataset"] + RULES

    print("== Sample complexities (steps; inf = unsolved) ==")
    tab = pd.DataFrame({f"{s} {a}": emp[(s, a)] for a in ["PPO", "DQN"] for s in sources})
    tab.index = [n.replace("MiniGrid-", "").replace("-v0", "") for n in tab.index]
    print(tab.map(lambda v: "inf" if not np.isfinite(v) else f"{v:.3g}").to_string())
    print()
    for r in RULES:
        print(f"  {r}: {RULE_NAMES[r]}")
    runs = pd.read_csv("results/reruns/runs_scored.csv")
    n_inf = {r: int((~np.isfinite(runs[r])).sum()) for r in RULES}
    print(f"  Our runs: cap 2M steps (paper 5M); median over 5 seeds, min over 2 settings.")
    print(f"  Single runs not solved within 2M (of {len(runs)}): {n_inf}.")
    print("  Every aggregated value is finite and < 2M, and comes from a setting with at most 2 unsolved seeds,")
    print("  so a 5M cap would give the same medians (unsolved seeds would still sort above them).\n")
    worst = runs.groupby(["env", "algo", "setting"])[RULES].agg(lambda x: (~np.isfinite(x)).sum())
    agg2 = agg.set_index(["env", "algo"])
    for (env, alg), row in agg2.iterrows():
        for r in RULES:
            used = [st for st in worst.loc[(env, alg)].index
                    if np.median(runs[(runs.env == env) & (runs.algo == alg) & (runs.setting == st)][r]) == row[r]]
            assert any(worst.loc[(env, alg, st), r] <= 2 for st in used), (env, alg, r)

    print("== Agreement between sources (Spearman of log sample complexity, solved MDPs in both) ==")
    for alg in ["PPO", "DQN"]:
        M = pd.DataFrame({s: np.log10(emp[(s, alg)].replace(np.inf, np.nan)) for s in sources})
        print(f"{alg}:")
        print(M.corr(method="spearman", min_periods=4).round(2).to_string())
        print()
    print("== Ratio of our runs to the paper / dataset (median over MDPs solved in both, ours / theirs) ==")
    for alg in ["PPO", "DQN"]:
        for ref in ["paper", "dataset"]:
            row = []
            for r in RULES:
                x, y = emp[(r, alg)], emp[(ref, alg)]
                ok = np.isfinite(x) & np.isfinite(y)
                row.append(f"{r} {np.median(x[ok] / y[ok]):6.2f}x (n={ok.sum()})")
            n_unsolved = (~np.isfinite(emp[(ref, alg)])).sum()
            print(f"  {alg} vs {ref:7s}: " + "  ".join(row) + f"   [{ref} unsolved: {n_unsolved}]")
    print()

    b_paper = bounds(m, "eh_bound")
    b_data = bounds(m, "eh_bound_csv")
    extra = {"1/P(random optimal)": 1 / m.reward_optimal_probability}
    print("== Table 2 on these 12 MDPs: Spearman rho / median ratio (EH = effective horizon) ==")
    print("   (paper column uses the paper's EH bound from G.4; all others the dataset's EH bound, = G.3)")
    rows = []
    for name in list(b_data) + list(extra):
        r = [name]
        for alg in ["PPO", "DQN"]:
            for s in sources:
                bb = (b_paper if s == "paper" else b_data).get(name, extra.get(name))
                e = emp[(s, alg)]
                r.append(f"{rho(bb, e):5.2f} / {ratio(bb, e):9.3g}")
        rows.append(r)
    cols = ["Bound"] + [f"{a} {s}" for a in ["PPO", "DQN"] for s in sources]
    T = pd.DataFrame(rows, columns=cols).set_index("Bound")
    for alg in ["PPO", "DQN"]:
        print(f"\n{alg}:")
        print(T[[c for c in cols[1:] if c.startswith(alg)]].to_string())
    print()

    print("== EH minus other bound, Spearman difference with game-clustered 95% CI ==")
    for alg in ["PPO", "DQN"]:
        for other in ["EPW", "Covering length", "UCB", "1/P(random optimal)"]:
            parts = []
            for s in sources:
                bd = b_paper if s == "paper" else b_data
                h = np.asarray(bd["Effective horizon"], float)
                o = np.asarray(bd.get(other, extra.get(other)), float)
                e = np.asarray(emp[(s, alg)], float)
                d = rho(h, e) - rho(o, e)
                ci = boot_ci(lambda i: rho(h[i], e[i]) - rho(o[i], e[i]), m.game.values)
                parts.append(f"{s} {d:+.2f} {ci}")
            print(f"  {alg} EH - {other:20s}: " + "  ".join(parts))
    print()

    print("== Seed spread: max / min over the 5 seeds, per MDP (setting with the lower R3 median; inf = a seed unsolved) ==")
    sp = []
    for (env, alg), g in runs.groupby(["env", "algo"]):
        best = g.groupby("setting")["R3"].median().idxmin()
        x = g[g.setting == best]
        sp.append({"env": env.replace("MiniGrid-", "").replace("-v0", ""), "algo": alg,
                   **{r: x[r].max() / x[r].min() for r in RULES}})
    sp = pd.DataFrame(sp)
    print(sp.pivot(index="env", columns="algo", values=RULES).round(1).to_string())
    print("Median over MDPs:", {f"{r} {a}": round(sp[sp.algo == a][r].median(), 1) for r in RULES for a in ["PPO", "DQN"]})
    print("Runs where training episodes became optimal (R3) but the greedy policy never did (R1 inf):",
          int((np.isfinite(runs.R3) & ~np.isfinite(runs.R1)).sum()))
    print()

    print("== Inputs: bounds per MDP (log10) ==")
    show = pd.DataFrame({k: np.log10(np.asarray(v, float)) for k, v in b_data.items()}, index=tab.index)
    show["H"], show["EPW W"], show["k_min"] = m.effective_horizon.values, m.epw.values, m.k_min.values
    show["P(rand opt)"] = m.reward_optimal_probability.values
    print(show.round(2).to_string())


if __name__ == "__main__":
    main()
