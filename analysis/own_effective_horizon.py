"""Claim 4: our own implementation of the effective horizon, written from the paper's definitions.

Independent of the authors' Julia code (only the input MDP files are shared). For each tabular MDP:
  - k_min (Definition 5.1, k-QVI-solvability) and the effective planning window EPW (Definition D.5);
  - the closed-form Theorem 5.4 bound on H_1;
  - the EXACT H_1 (Definition 5.2 with k = 1), under uniform random tie-breaking and under "lowest action
    index wins" ties (what the authors' GORP code does), for MDPs whose random-rollout returns are 0 or 1
    (all base MiniGrid MDPs): with 0/1 returns, GORP's estimate of each action is Binomial(m, q)/m,
    so the probability that GORP picks each action, and hence its failure probability P_m(E), can be
    computed exactly. We then search for the smallest m with P_m(E) < 1/2, like Appendix C.
The authors compute an UPPER bound on m_1 (Appendix C), so we expect exact H_1 <= their H.

Usage (from the repo root):
    python analysis/own_effective_horizon.py [--bridge ~/data/bridge] > results/own_effective_horizon/output.txt
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import math

from numba import njit

OPT_TOL = 1e-4  # "action is optimal" tolerance on Q* (rewards come in steps of >= 0.05)
TIE_RTOL = 1e-9  # greedy ties on Q^k


def value_iteration(tr, R, T):
    """Q^rand and Q* indexed by steps to go h = 1..T (index 0 unused). Shapes (T+1, S, A)."""
    S, A = tr.shape
    nxt, term = np.maximum(tr, 0), tr < 0
    Qr, Qs = np.zeros((T + 1, S, A)), np.zeros((T + 1, S, A))
    vr, vs = np.zeros(S), np.zeros(S)
    for h in range(1, T + 1):
        Qr[h] = R + np.where(term, 0.0, vr[nxt])
        Qs[h] = R + np.where(term, 0.0, vs[nxt])
        vr, vs = Qr[h].mean(1), Qs[h].max(1)
    return Qr, Qs


def all_greedy_optimal(Qk, Qs, tr, T):
    """True if every policy greedy w.r.t. Qk (any tie-break) is optimal, starting from state 0."""
    reach = np.array([0])
    for h in range(T, 0, -1):
        q = Qk[h][reach]
        greedy = q >= q.max(1, keepdims=True) - TIE_RTOL * np.abs(q).max(1, keepdims=True)
        opt = Qs[h][reach] >= Qs[h][reach].max(1, keepdims=True) - OPT_TOL
        if (greedy & ~opt).any():
            return False
        n = tr[reach][greedy]
        reach = np.unique(n[n >= 0])
        if len(reach) == 0:
            return True
    return True


def min_k(Q1, Qs, tr, R, T, k_max=None):
    """Smallest k with all policies greedy on Q^k optimal; Q^{i+1}_h = R + max_a' Q^i_{h-1}(f(s,a), a')."""
    nxt, term = np.maximum(tr, 0), tr < 0
    Q = Q1.copy()
    for k in range(1, (k_max or T) + 1):
        if all_greedy_optimal(Q, Qs, tr, T):
            return k
        new = Q.copy()
        for h in range(2, T + 1):
            new[h] = R + np.where(term, 0.0, Q[h - 1].max(1)[nxt])
        Q = new
    return np.inf


def optimal_reachable(Qs, tr, T):
    """S_opt: states reachable at each h by taking only optimal actions from state 0."""
    sets, reach = {}, np.array([0])
    for h in range(T, 0, -1):
        sets[h] = reach
        opt = Qs[h][reach] >= Qs[h][reach].max(1, keepdims=True) - OPT_TOL
        n = tr[reach][opt]
        reach = np.unique(n[n >= 0])
        if len(reach) == 0:
            break
    return sets


def theorem_5_4(Qr, Qs, sopt, A, T):
    """Closed-form Theorem 5.4 bound on H_1 (needs 1-QVI-solvable and nonnegative rewards)."""
    worst = 0.0
    for h, states in sopt.items():
        q = Qr[h][states]
        mx = q.max(1)
        is_max = q >= mx[:, None] - TIE_RTOL * np.abs(mx)[:, None]
        second = np.where(is_max, -np.inf, q).max(1)
        gap = mx - second
        ok = np.isfinite(second) & (gap > 0)
        if ok.any():
            v = Qs[h][states].max(1)
            worst = max(worst, np.max((mx * v / gap**2)[ok]))
    if worst == 0:
        return 1.0
    return 1 + np.log(worst) / np.log(A) + np.log(6 * np.log(2 * T * A)) / np.log(A)


@njit(cache=True)
def _window(m, q):
    sd = math.sqrt(m * q * (1 - q))
    return max(0, int(m * q - 12 * sd - 2)), min(m, int(m * q + 12 * sd + 2))


@njit(cache=True)
def _logpmf(x, m, q):
    if q <= 0:
        return 0.0 if x == 0 else -np.inf
    if q >= 1:
        return 0.0 if x == m else -np.inf
    return (math.lgamma(m + 1) - math.lgamma(x + 1) - math.lgamma(m - x + 1)
            + x * math.log(q) + (m - x) * math.log1p(-q))


@njit(cache=True)
def _choice_probs(q, m, first_wins):
    """P(GORP picks each action) when action a's estimate is Binomial(m, q_a)/m, ties broken uniformly.
    Each Binomial is evaluated on mean +- 12 sd (outside mass < 1e-30)."""
    A = len(q)
    lo, hi = np.zeros(A, np.int64), np.zeros(A, np.int64)
    for b in range(A):
        lo[b], hi[b] = _window(m, q[b])
    W = int((hi - lo).max()) + 1
    pmf, cum = np.zeros((A, W)), np.zeros((A, W + 1))  # cum[b, i] = P(X_b < lo_b + i)
    for b in range(A):
        for i in range(hi[b] - lo[b] + 1):
            pmf[b, i] = math.exp(_logpmf(lo[b] + i, m, q[b]))
            cum[b, i + 1] = cum[b, i] + pmf[b, i]
        for i in range(hi[b] - lo[b] + 2, W + 1):
            cum[b, i] = cum[b, hi[b] - lo[b] + 1]
    out = np.zeros(A)
    poly = np.zeros(A)
    for a in range(A):
        tot = 0.0
        for i in range(hi[a] - lo[a] + 1):
            x = lo[a] + i
            pa = pmf[a, i]
            if pa == 0.0:
                continue
            poly[:] = 0.0
            poly[0] = 1.0
            for b in range(A):
                if b == a:
                    continue
                if x < lo[b]:
                    lt, eq = 0.0, 0.0
                elif x > hi[b]:
                    lt, eq = 1.0, 0.0
                else:
                    lt, eq = cum[b, x - lo[b]], pmf[b, x - lo[b]]
                if first_wins:  # ties go to the lowest action index (Julia's findmax, used in the authors' GORP)
                    if b > a:
                        lt, eq = lt + eq, 0.0
                    else:
                        eq = 0.0
                for j in range(A - 1, 0, -1):
                    poly[j] = poly[j] * lt + poly[j - 1] * eq
                poly[0] = poly[0] * lt
            w = 0.0
            for j in range(A):
                w += poly[j] / (j + 1)
            tot += pa * w
        out[a] = tot
    return out / out.sum()


_cache = {}
TIE_BREAK = {"first_wins": False}  # False: uniform random ties (our reading of Algorithm 1)


def choice_probs(q, m):
    first = TIE_BREAK["first_wins"]
    key = (m, first, tuple(np.round(q, 15)))
    if key not in _cache:
        if np.all(q == q[0]) and not first:
            _cache[key] = np.full(len(q), 1.0 / len(q))
        else:
            _cache[key] = _choice_probs(np.asarray(q, float), int(m), first)
    return _cache[key]


def failure_prob(m, Qr, Qs, tr, sopt, T):
    """Exact P_m(E) for k = 1 GORP (0/1 returns), by the recursion over optimal-reachable states."""
    _cache.clear()  # the cache is per m; keeping it across m grows without bound on large MDPs
    pe = {}  # pe[(h, s)] = P(some later action is suboptimal | at s with h steps to go, all optimal so far)
    for h in sorted(sopt):
        for s in sopt[h]:
            q = np.clip(Qr[h][s], 0, 1)
            p = choice_probs(q, m)
            opt = Qs[h][s] >= Qs[h][s].max() - OPT_TOL
            f = p[~opt].sum()
            for a in np.where(opt)[0]:
                n = tr[s, a]
                if n >= 0 and h > 1:
                    f += p[a] * pe.get((h - 1, n), 0.0)
            pe[(h, s)] = f
    return pe[(T, 0)]


def exact_h1(Qr, Qs, tr, sopt, A, T, m_cap=1e13):
    f = lambda m: failure_prob(int(m), Qr, Qs, tr, sopt, T)
    if f(1) < 0.5:
        return 1.0, 1
    lo, hi = 1, 2
    while f(hi) >= 0.5:
        lo, hi = hi, hi * 4
        if hi > m_cap:
            return np.inf, None
    while hi > lo + 1 and (hi - lo) / hi > 1e-2:  # same stopping rule as Appendix C
        mid = int(np.sqrt(lo * hi)) if hi > 4 * lo else (lo + hi) // 2
        mid = min(max(mid, lo + 1), hi - 1)
        if f(mid) < 0.5:
            hi = mid
        else:
            lo = mid
    return 1 + np.log(hi) / np.log(A), hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge", default=os.path.expanduser("~/data/bridge"))
    ap.add_argument("--resume", default=None, help="CSV of finished rows; skip those and append new ones")
    a = ap.parse_args()
    ds = pd.read_csv("data/summary.csv").set_index("mdp_name")
    rows = []
    done = set()
    if a.resume and os.path.exists(a.resume):
        prev = pd.read_csv(a.resume)
        rows, done = prev.to_dict("records"), set(prev.mdp)
    for d in sorted(glob.glob(os.path.join(a.bridge, "mdps*", "*"))):
        if os.path.basename(d).replace("MiniGrid-", "").replace("-v0", "") in done:
            continue
        name = os.path.basename(d)
        z = np.load(os.path.join(d, "consolidated.npz"))
        tr, R = z["transitions"].astype(np.int64), z["rewards"].astype(np.float64)
        T, A = int(ds.loc[name, "horizon"]), tr.shape[1]
        t0 = time.time()
        Qr, Qs = value_iteration(tr, R, T)
        k = min_k(Qr, Qs, tr, R, T)
        Rq = np.broadcast_to(R, Qr.shape).copy()
        Rq[0] = 0
        epw = min_k(Rq, Qs, tr, R, T)
        sopt = optimal_reachable(Qs, tr, T)
        zero_one = set(np.unique(R)) <= {0.0, 1.0} and not ((R != 0) & (tr >= 0)).any()
        th = theorem_5_4(Qr, Qs, sopt, A, T) if (k == 1 and (R >= 0).all()) else np.nan
        TIE_BREAK["first_wins"] = False
        h1, m1 = exact_h1(Qr, Qs, tr, sopt, A, T) if zero_one else (np.nan, None)
        TIE_BREAK["first_wins"] = True  # as in the authors' run_gorp.jl (Julia findmax)
        h1f, _ = exact_h1(Qr, Qs, tr, sopt, A, T) if zero_one else (np.nan, None)
        TIE_BREAK["first_wins"] = False
        an = json.load(open(os.path.join(d, "consolidated_analyzed.json")))
        gb = json.load(open(os.path.join(d, "consolidated_gorp_bounds.json")))
        h1_auth = gb["k_results"].get("1", {}).get("effective_horizon")
        rows.append(dict(
            mdp=name.replace("MiniGrid-", "").replace("-v0", ""), states=tr.shape[0], A=A,
            k_min_ours=k, k_min_auth=an["min_k"], epw_ours=epw, epw_auth=an["epw"],
            H1_exact_ours=h1, H1_exact_first_ties=h1f, H1_bound_auth=np.nan if h1_auth is None else h1_auth,
            H_dataset=ds.loc[name, "effective_horizon"], H1_thm54_ours=th,
            gorp_predicted_exact=T**2 * A * m1 if m1 else np.nan, seconds=round(time.time() - t0, 1)))
        print(f"done {name} in {rows[-1]['seconds']}s", flush=True)
        if a.resume:
            pd.DataFrame(rows).to_csv(a.resume, index=False)
    df = pd.DataFrame(rows).drop(columns=["gorp_empirical_k1"], errors="ignore")
    # empirical GORP (dataset = paper Table G.4): steps GORP actually used, best k; it counts only the
    # iterations until the episode ends, so it can be below T^2 A^k m
    df["gorp_empirical"] = [ds.loc[f"MiniGrid-{n}-v0", "sample_complexity_gorp"] for n in df.mdp]
    pd.set_option("display.width", 250)
    print()
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}" if abs(v) < 1e4 else f"{v:.3g}"))
    print()
    print("k_min matches authors:", int((df.k_min_ours == df.k_min_auth).sum()), "/", len(df))
    print("EPW matches authors:  ", int((df.epw_ours == df.epw_auth).sum()), "/", len(df))
    e = df.dropna(subset=["H1_exact_ours", "H1_bound_auth"])
    e = e[np.isfinite(e.H1_exact_ours) & np.isfinite(e.H1_bound_auth)]
    gap = e.H1_bound_auth - e.H1_exact_ours
    print(f"Exact H_1 vs authors' bound (n={len(e)}): bound - exact median {gap.median():.3f}, "
          f"min {gap.min():.3f}, max {gap.max():.3f}; exact <= bound in {(gap >= -1e-9).sum()} of {len(e)}")
    f = df.dropna(subset=["H1_exact_first_ties", "H1_bound_auth"])
    f = f[np.isfinite(f.H1_exact_first_ties) & np.isfinite(f.H1_bound_auth)]
    print(f"With lowest-index tie-breaking (authors' GORP code): exact <= bound in "
          f"{(f.H1_bound_auth - f.H1_exact_first_ties >= -1e-9).sum()} of {len(f)}; bound - exact median "
          f"{(f.H1_bound_auth - f.H1_exact_first_ties).median():.3f}; tie rule changes H_1 by more than 0.1 in "
          f"{((f.H1_exact_first_ties - f.H1_exact_ours).abs() > 0.1).sum()} of {len(f)}")
    print("Authors' bound / exact, in rollouts m: median", round(float(np.median(e.A.astype(float) ** gap)), 1),
          "x, range", round(float((e.A.astype(float) ** gap).min()), 1), "-", round(float((e.A.astype(float) ** gap).max()), 1), "x")
    g = df.dropna(subset=["gorp_predicted_exact"])
    g = g[np.isfinite(g.gorp_empirical)]
    r = g.gorp_empirical / g.gorp_predicted_exact
    print(f"Empirical GORP / our exact prediction T^2 A m_1: median {np.median(r):.2f}, range {r.min():.2f}-{r.max():.2f} "
          f"(n={len(g)}; DoorKey-8x8 excluded: GORP was not solved within its 1e8-step budget, and we predict 2.05e8)")


if __name__ == "__main__":
    main()
