"""Claim 3 'why' check: does discounting (gamma = 0.99, as PPO/DQN use in MiniGrid) change which policy is optimal
in the shaped MDPs? For each shaping strength c we solve the tabular MDP exactly (finite horizon T = 100) with
gamma = 1 and gamma = 0.99, follow the optimal policy from the start state, and report whether it reaches the goal.

Usage (from the repo root): python analysis/shaping_optimal_policy_check.py > results/shaping_why/optimal_policy_check.txt
"""
import sys, os, numpy as np
sys.path.insert(0, "analysis")
from build_scaled_shaping import shaping_term
bridge = os.path.expanduser("~/data/bridge")
for base, sh, cs in [("MiniGrid-DoorKey-6x6-v0", "OpenDoorsPickupShaped", [0, .5, 1, 2, -1]),
                     ("MiniGrid-LavaCrossingS9N1-v0", "DistanceShaped", [0, .5, 1, 2])]:
    b, F = shaping_term(bridge, base, sh)
    tr = b["transitions"].astype(int); Rb = b["rewards"].astype(float)
    nxt, term = np.maximum(tr, 0), tr < 0
    for c in cs:
        R = Rb + c * F
        for g in [1.0, 0.99]:
            # finite-horizon (T=100) discounted value iteration, time-dependent greedy policy
            V = np.zeros(len(tr)); pol = []
            for h in range(100):
                Q = R + g * np.where(term, 0, V[nxt]); pol.append(Q.argmax(1)); V = Q.max(1)
            pol = pol[::-1]
            s, ret, base_ret, steps = 0, 0.0, 0.0, 0
            for t in range(100):
                a = pol[t][s]; ret += R[s, a]; base_ret += Rb[s, a]; steps += 1
                if tr[s, a] < 0: break
                s = tr[s, a]
            print(f"{base[9:-3]:22s} c={c:4g} gamma={g}: optimal policy reaches goal={base_ret>0.5}, steps={steps}, shaped return={ret:.2f}")
