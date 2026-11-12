"""Claim 3 'why' (theory side): why does H barely move when the bonus is scaled?

GORP (k = 1) estimates each action's random-policy Q-value from m random rollouts and takes the best. It needs
few rollouts when the best action's Q-value stands out clearly from the runner-up relative to the noise of a
single rollout. So along the path GORP takes (argmax of the exact random-policy Q at each step), we print per step:
  adv    = Q_rand(best) - Q_rand(runner-up)          (the signal)
  sd     = standard deviation of one random-rollout return after the best action (the noise)
  snr    = adv / sd                                  (rollouts needed scale roughly like 1 / snr^2)
and the shaping's contribution to Q_rand, split into the part common to all actions (cannot help choose) and
the part that differs between actions (can help choose).

Why this matters: the authors' door/key bonus is potential-based with gamma = 1 (recovered Phi has 0
inconsistencies, analysis/tabular_q_shaping.py) and never reset at the end, so the shaped return of any episode is
base return + c * (Phi(final state) - Phi(start)). Under random play, Phi(final state) depends little on the first
action, so the bonus adds mostly a common offset, plus noise.

Usage (from the repo root): python analysis/shaping_gap_profile.py > results/shaping_why/gap_profile.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from build_scaled_shaping import shaping_term  # noqa: E402

T = 100
ACTIONS = ["left", "right", "forward", "pickup", "drop", "toggle"]


def random_moments(tr, R):
    """Q-value (mean) and second moment of the random policy's return, per steps-to-go h."""
    S, A = tr.shape
    nxt, term = np.maximum(tr, 0), tr < 0
    m1, m2 = np.zeros(S), np.zeros(S)
    Q1, Q2 = [None], [None]
    for h in range(1, T + 1):
        f1 = np.where(term, 0.0, m1[nxt])
        f2 = np.where(term, 0.0, m2[nxt])
        q1 = R + f1
        q2 = R**2 + 2 * R * f1 + f2
        Q1.append(q1)
        Q2.append(q2)
        m1, m2 = q1.mean(1), q2.mean(1)
    return Q1, Q2


def main():
    bridge = os.path.expanduser("~/data/bridge")
    for base, sh, cs in [("MiniGrid-DoorKey-6x6-v0", "OpenDoorsPickupShaped", [0, 0.5, 1, 2, -1]),
                         ("MiniGrid-LavaCrossingS9N1-v0", "DistanceShaped", [0, 0.5, 1, 2])]:
        b, F = shaping_term(bridge, base, sh)
        tr = b["transitions"].astype(np.int64)
        Rb = b["rewards"].astype(float)
        Qb, _ = random_moments(tr, Rb)
        print(f"\n===== {base}")
        summary = []
        for c in cs:
            Q1, Q2 = random_moments(tr, Rb + c * F)
            s, h, rows = 0, T, []
            while h >= 1 and len(rows) < 40:
                q = Q1[h][s]
                order = np.argsort(-q)
                a, a2 = order[0], order[1]
                adv = q[a] - q[a2]
                sd = np.sqrt(max(Q2[h][s, a] - q[a] ** 2, 1e-30))
                d = q - Qb[h][s]  # shaping's contribution to each action's random Q
                rows.append((T - h, ACTIONS[a], adv, sd, adv / sd, d.mean(), d.max() - d.min()))
                if tr[s, a] < 0:
                    break
                s, h = tr[s, a], h - 1
            reached = tr[s, a] < 0 and Rb[s, a] > 0.5
            snr = np.array([r[4] for r in rows])
            i = int(np.argmin(snr))
            summary.append((c, len(rows), reached, rows[i][0], rows[i][1], rows[i][4],
                            np.mean([r[5] for r in rows]), np.mean([r[6] for r in rows])))
            print(f"\nc = {c:g}: greedy-on-random path, {len(rows)} steps, reaches goal: {reached}")
            print("  step action      adv        sd       snr   shaping: common part   action-specific spread")
            for r in rows[:16]:
                print(f"  {r[0]:4d} {r[1]:8s} {r[2]:9.2e} {r[3]:9.2e} {r[4]:9.2e}   {r[5]:12.3f}   {r[6]:12.3f}")
        print("\nSummary per c: weakest step on the path (sets how many rollouts GORP needs), and the shaping split")
        print("    c  steps  goal   weakest_step action   snr_min    shaping_common(mean)  shaping_action_spread(mean)")
        for c, n, g, st, act, smin, cm, sp in summary:
            print(f"  {c:4g}  {n:5d}  {str(g):5s}  {st:12d} {act:7s}  {smin:9.2e}  {cm:20.3f}  {sp:26.3f}")


if __name__ == "__main__":
    main()
