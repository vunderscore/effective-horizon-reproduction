"""Claim 3 'why': does plain tabular Q-learning also get stuck on the shaping bonus?

DQN on shaped DoorKey-6x6 learns to collect the key bonus in ~100% of episodes but almost never reaches the goal,
although the exact optimal policy (gamma = 0.99) still goes to the goal (analysis/shaping_optimal_policy_check.py).
To separate "exploration + bonus" from "neural-network function approximation", we run tabular Q-learning with
the same epsilon-greedy schedules as DQN (linear decay to 0.01 over 500k or 5M steps), gamma = 0.99, horizon 100,
on the exact tabular MDPs (base + c * shaping), 2M steps, 5 seeds each.

Also runs a *potential-based* version of the same bonuses (Ng et al. 1999 with gamma = 0.99, potential 0 at the
end of the episode, Grzes 2017): the potential Phi(s) is recovered from the authors' shaping (which equals
Phi(s') - Phi(s) for door/key bonuses) by walking the transition graph from the start state.

Usage (from the repo root): python analysis/tabular_q_shaping.py > results/shaping_why/tabular_q.txt
"""
import os
import sys
from collections import deque

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, os.path.dirname(__file__))
from build_scaled_shaping import shaping_term  # noqa: E402

GAMMA, T, STEPS, ALPHA = 0.99, 100, 2_000_000, 0.5
BRIDGE = os.path.expanduser("~/data/bridge")


def potential_from_shaping(tr, F):
    """Phi with Phi(start) = 0 and F(s, a) = Phi(s') - Phi(s) on every non-terminal transition; checks consistency."""
    S = len(tr)
    phi = np.full(S, np.nan)
    phi[0] = 0.0
    q = deque([0])
    bad = 0
    while q:
        s = q.popleft()
        for a in range(tr.shape[1]):
            n = tr[s, a]
            if n < 0:
                continue
            v = phi[s] + F[s, a]
            if np.isnan(phi[n]):
                phi[n] = v
                q.append(n)
            elif abs(phi[n] - v) > 1e-6:
                bad += 1
    return np.nan_to_num(phi), bad


@njit(cache=True)
def q_learning(tr, R, Rbase, eps_decay, seed, steps, gamma, alpha, horizon):
    np.random.seed(seed)
    S, A = tr.shape
    Q = np.zeros((S, A))
    n_win = steps // 100_000 + 1
    goal_eps, all_eps = np.zeros(n_win), np.zeros(n_win)
    first_greedy_goal = -1
    s, t, base_ret = 0, 0, 0.0
    for step in range(steps):
        eps = max(0.01, 1.0 - 0.99 * step / eps_decay)
        if np.random.random() < eps:
            a = np.random.randint(A)
        else:
            best = Q[s].max()
            cand = np.flatnonzero(Q[s] >= best - 1e-12)
            a = cand[np.random.randint(len(cand))]
        n = tr[s, a]
        target = R[s, a] + (0.0 if n < 0 else gamma * Q[n].max())
        Q[s, a] += alpha * (target - Q[s, a])
        base_ret += Rbase[s, a]
        t += 1
        if n < 0 or t >= horizon:  # time limit: bootstrap above (non-terminal), but reset the episode
            w = step // 100_000
            all_eps[w] += 1
            goal_eps[w] += base_ret > 0.5
            s, t, base_ret = 0, 0, 0.0
        else:
            s = n
        if first_greedy_goal < 0 and step % 1000 == 0:  # greedy evaluation every 1k steps
            g, ret = 0, 0.0
            for k in range(horizon):
                ga = np.argmax(Q[g])
                ret += Rbase[g, ga]
                if tr[g, ga] < 0:
                    break
                g = tr[g, ga]
            if ret > 0.5:
                first_greedy_goal = step
    return goal_eps / np.maximum(all_eps, 1), first_greedy_goal


def main():
    rows = []
    for base, sh, cs in [("MiniGrid-DoorKey-6x6-v0", "OpenDoorsPickupShaped", [-1, 0, 0.5, 1, 2]),
                         ("MiniGrid-LavaCrossingS9N1-v0", "DistanceShaped", [0, 0.5, 1, 2])]:
        b, F = shaping_term(BRIDGE, base, sh)
        tr = b["transitions"].astype(np.int64)
        Rb = b["rewards"].astype(np.float64)
        phi, bad = potential_from_shaping(tr, F)
        print(f"{base}: potential recovered from the authors' shaping, inconsistent transitions = {bad}")
        nxt, term = np.maximum(tr, 0), tr < 0
        F_pbrs = np.where(term, -phi[:, None], GAMMA * phi[nxt] - phi[:, None])  # Phi = 0 at episode end
        for kind, FF in [("authors", F), ("potential-based", F_pbrs)]:
            for c in cs:
                if kind == "potential-based" and c == 0:
                    continue
                R = Rb + c * FF
                for decay in [500_000, 5_000_000]:
                    for seed in range(5):
                        share, first = q_learning(tr, R, Rb, decay, seed, STEPS, GAMMA, ALPHA, T)
                        rows.append(dict(mdp=base[9:-3], shaping=kind, c=c, eps_decay=decay, seed=seed,
                                         first_greedy_goal=np.inf if first < 0 else first,
                                         goal_share_last_window=share[STEPS // 100_000 - 1],
                                         goal_share_at_500k=share[4]))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    agg = (df.groupby(["mdp", "shaping", "c", "eps_decay"])
             .agg(first_greedy_goal_median=("first_greedy_goal", "median"),
                  solved_seeds=("first_greedy_goal", lambda x: int(np.isfinite(x).sum())),
                  goal_share_end=("goal_share_last_window", "median"),
                  goal_share_500k=("goal_share_at_500k", "median")).reset_index())
    print("\nTabular Q-learning, 2M steps, 5 seeds (median); goal shares are of training episodes (epsilon-greedy)")
    print(agg.to_string(index=False))
    df.to_csv("results/shaping_why/tabular_q_runs.csv", index=False)


if __name__ == "__main__":
    main()
