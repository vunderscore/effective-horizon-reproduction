"""Claim 4: the Figure 2 toy MDPs (sparse / dense / delayed rewards), built as tabular MDPs.

Paper (Section 5.1): (a) sparse rewards give H ~ T; (b) dense rewards give H = O~(1); (c) the same rewards
delayed to the end keep H = O~(1), because GORP's random rollouts see delayed rewards. The effective planning
window (EPW) should be 1 for (b) but T for (a) and (c), so H and EPW disagree exactly on delayed rewards.

Structure (A actions, horizon T): one "correct" action per step keeps you on the path; any other action
leaves it for good.
  (a) reward 1 only for completing the whole path;
  (b) reward 1 for every correct action;
  (c) like (b), but the count of correct actions is paid at the last step.

For each MDP we compute, with our own code (analysis/own_effective_horizon.py): k_min, EPW, the Theorem 5.4
bound, and H_1, the k = 1 effective horizon.
  - (a) has 0/1 returns, so H_1 is exact.
  - (b) and (c): we know each action's exact random-rollout return distribution, so GORP's choice
    probabilities can be estimated by sampling the m-sample mean directly (40,000 draws per state).
We also write the MDPs as .npz files, so the authors' Julia code can be run on them
(analysis/run_figure2_julia.sh).

Usage (from the repo root):
    python analysis/figure2_synthetic.py [--out ~/data/figure2] > results/figure2_synthetic/output.txt
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from own_effective_horizon import (exact_h1, min_k, optimal_reachable, theorem_5_4,  # noqa: E402
                                   value_iteration)

N_DRAWS = 40_000
rng = np.random.default_rng(0)


def build(kind, T, A):
    """Returns transitions (S, A) with -1 = episode ends, and rewards (S, A). State 0 is the start."""
    if kind in ("sparse", "dense"):
        S = T + 1  # path states 0..T-1, sink T
        tr = np.full((S, A), T)
        R = np.zeros((S, A))
        for t in range(T):
            tr[t, 0] = t + 1 if t < T - 1 else -1
            if kind == "dense" or t == T - 1:
                R[t, 0] = 1.0
        tr[T - 1, 1:] = -1
        return tr, R
    # delayed: path states 0..T-1, then off-path states (t, c) = "at step t, made c correct moves, then left"
    off = {}
    for t in range(1, T):
        for c in range(t):
            off[(t, c)] = T + len(off)
    S = T + len(off)
    tr = np.full((S, A), -1)
    R = np.zeros((S, A))
    for t in range(T):
        last = t == T - 1
        tr[t, 0] = -1 if last else t + 1
        R[t, 0] = T if last else 0
        tr[t, 1:] = -1 if last else off[(t + 1, t)]
        R[t, 1:] = t if last else 0
    for (t, c), s in off.items():
        last = t == T - 1
        tr[s, :] = -1 if last else off[(t + 1, c)]
        R[s, :] = c if last else 0
    return tr, R


def return_dists(tr, R, T, support):
    """qd[h][s, a] = distribution of the return of taking a in s (h steps to go), then acting randomly;
    returns are integers 0..support-1 in these MDPs."""
    S, A = tr.shape
    nxt, term = np.maximum(tr, 0), tr < 0
    e0 = np.eye(support)[0]
    v = np.tile(e0, (S, 1))  # h = 0: return 0
    qd = [None]
    for h in range(1, T + 1):
        q = np.zeros((S, A, support))
        for a in range(A):
            future = v[nxt[:, a]].copy()
            future[term[:, a]] = e0
            r = R[:, a].astype(int)
            idx = (np.arange(support)[None, :] - r[:, None]) % support  # shift each row right by its reward
            q[:, a] = np.take_along_axis(future, idx, 1)
        qd.append(q)
        v = q.mean(1)
    return qd


def mc_choice_probs(qdist, m):
    """Estimate P(GORP picks each action) by sampling the m-rollout mean of each action directly."""
    A, K = qdist.shape
    vals = np.arange(K)
    means = np.stack([rng.multinomial(m, qdist[a] / qdist[a].sum(), size=N_DRAWS) @ vals / m for a in range(A)], 1)
    means = means + rng.random(means.shape) * 1e-9  # uniform random tie-breaking
    return np.bincount(means.argmax(1), minlength=A) / N_DRAWS


def mc_h1(tr, R, Qs, sopt, T, A):
    qd = return_dists(tr, R, T, int(round(Qs[T][0].max())) + 2)

    def fail(m):
        pe = {}
        for h in sorted(sopt):
            for s in sopt[h]:
                p = mc_choice_probs(qd[h][s], m)
                opt = Qs[h][s] >= Qs[h][s].max() - 1e-4
                f = p[~opt].sum() + sum(p[a] * pe.get((h - 1, tr[s, a]), 0.0)
                                        for a in np.where(opt)[0] if tr[s, a] >= 0 and h > 1)
                pe[(h, s)] = f
        return pe[(T, 0)]

    if fail(1) < 0.5:
        return 1.0
    lo, hi = 1, 2
    while fail(hi) >= 0.5:
        lo, hi = hi, hi * 2
    while hi - lo > 1 and (hi - lo) / hi > 1e-2:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if fail(mid) < 0.5 else (mid, hi)
    return 1 + np.log(hi) / np.log(A)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/data/figure2"))
    a = ap.parse_args()
    rows = []
    for A in [2, 4]:
        for T in [5, 10, 15, 20]:
            for kind in ["sparse", "dense", "delayed"]:
                tr, R = build(kind, T, A)
                Qr, Qs = value_iteration(tr, R, T)
                k = min_k(Qr, Qs, tr, R, T)
                Rq = np.broadcast_to(R, Qr.shape).copy()
                Rq[0] = 0
                epw = min_k(Rq, Qs, tr, R, T)
                sopt = optimal_reachable(Qs, tr, T)
                th = theorem_5_4(Qr, Qs, sopt, A, T)
                if kind == "sparse":
                    h1 = exact_h1(Qr, Qs, tr, sopt, A, T, m_cap=1e16)[0]
                    how = "exact"
                else:
                    h1, how = mc_h1(tr, R, Qs, sopt, T, A), "sampled"
                name = f"fig2_{kind}_T{T}_A{A}"
                os.makedirs(os.path.join(a.out, name), exist_ok=True)
                np.savez_compressed(os.path.join(a.out, name, "consolidated.npz"),
                                    transitions=tr.astype(np.int64), rewards=R.astype(np.float32))
                auth = {}
                fa, fb = (os.path.join(a.out, name, f) for f in ("consolidated_analyzed.json", "consolidated_gorp_bounds.json"))
                if os.path.exists(fa) and os.path.exists(fb):
                    an, bo = json.load(open(fa)), json.load(open(fb))
                    hb = bo["k_results"].get("1", {}).get("effective_horizon")
                    auth = dict(k_min_auth=an["min_k"], EPW_auth=an["epw"],
                                H1_bound_auth=np.inf if hb is None else round(hb, 2))
                rows.append(dict(mdp=name, kind=kind, T=T, A=A, states=tr.shape[0], k_min=k, EPW=epw,
                                 H1=round(h1, 2), H1_method=how, thm54_bound=round(th, 2), **auth))
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "figure2_synthetic", "rows.csv"), index=False)
    print()
    pd.set_option("display.width", 200)
    for A in [2, 4]:
        print(f"A = {A}:  H_1 (EPW) per horizon T")
        cols = ["H1", "EPW", "thm54_bound"] + (["H1_bound_auth", "EPW_auth"] if "EPW_auth" in df else [])
        print(df[df.A == A].pivot(index="T", columns="kind", values=cols).to_string())
        print()
    if "EPW_auth" in df:
        print("Our k_min equals the authors' in", int((df.k_min == df.k_min_auth).sum()), "of", len(df),
              "; our EPW equals theirs in", int((df.EPW == df.EPW_auth).sum()), "of", len(df))
        print("Our exact/sampled H_1 <= authors' bound in", int((df.H1 <= df.H1_bound_auth + 1e-9).sum()), "of", len(df))


if __name__ == "__main__":
    main()
