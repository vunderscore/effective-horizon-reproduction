"""Exact optimal and random-policy returns of a tabular BRIDGE MDP (gamma=1)."""
import sys, numpy as np
d = np.load(sys.argv[1]); T = int(sys.argv[2])
P, R = d["transitions"], d["rewards"]; S, A = P.shape
Vopt = np.zeros(S); Vrand = np.zeros(S)
for _ in range(T):  # backward induction over the horizon
    nxt_o = np.where(P >= 0, Vopt[np.maximum(P, 0)], 0.0)
    nxt_r = np.where(P >= 0, Vrand[np.maximum(P, 0)], 0.0)
    Vopt = (R + nxt_o).max(1); Vrand = (R + nxt_r).mean(1)
print(f"states={S} actions={A} optimal_return={Vopt[0]:g} random_return={Vrand[0]:g}")
