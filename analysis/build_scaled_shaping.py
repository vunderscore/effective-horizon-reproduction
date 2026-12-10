"""Build reward-shaping MDPs at arbitrary strength c (Claim 3 dose-response).

The BRIDGE shaped MDPs contain exactly the same states and dynamics as their base MDP,
only numbered differently. We match states by their stored game state (`states` bytes),
take the shaping term F = R_shaped - R_base, and write a new tabular MDP with rewards
R_base + c * F (base state numbering). c = 0 reproduces the base MDP and c = 1 the
authors' shaped MDP, which we use as checks.

Usage (from the repo root):
    python analysis/build_scaled_shaping.py [--bridge ~/data/bridge] [--out ~/data/scaled]
Writes <out>/<name>_c<c>/consolidated.npz and prints a summary (exact optimal return,
random-policy return and P(random episode optimal) for each c).
"""
import argparse
import os

import numpy as np

EXPERIMENTS = [  # (base MDP, shaping that helps it in the authors' data)
    ("MiniGrid-DoorKey-6x6-v0", "OpenDoorsPickupShaped"),
    ("MiniGrid-DoorKey-8x8-v0", "OpenDoorsPickupShaped"),
    ("MiniGrid-LavaCrossingS9N1-v0", "DistanceShaped"),
]
SCALES = [0.0, 0.5, 1.0, 2.0, -1.0]
HORIZON = 100


def state_keys(d):
    return [d["states"][i, : d["state_lengths"][i]].tobytes() for i in range(len(d["state_lengths"]))]


def shaping_term(bridge, base, shaped):
    b = np.load(os.path.join(bridge, "mdps", base, "consolidated.npz"))
    s = np.load(os.path.join(bridge, "mdps_with_reward_shaping", base.replace("-v0", f"-{shaped}-v0"), "consolidated.npz"))
    index_in_base = {k: i for i, k in enumerate(state_keys(b))}
    m = np.array([index_in_base[k] for k in state_keys(s)])  # shaped state -> base state
    assert len(set(m)) == len(m), "state match is not one-to-one"
    mapped = np.where(s["transitions"] >= 0, m[np.maximum(s["transitions"], 0)], -1)
    assert np.array_equal(mapped, b["transitions"][m]), "dynamics differ"
    F = np.zeros_like(b["rewards"], dtype=float)
    F[m] = s["rewards"] - b["rewards"][m]
    return b, F


def returns(transitions, rewards, horizon=HORIZON):
    """Exact optimal return, random-policy return and P(random episode optimal), by backward induction."""
    S = len(transitions)
    nxt = np.maximum(transitions, 0)
    term = transitions < 0
    v_opt, v_rand = np.zeros(S), np.zeros(S)
    for _ in range(horizon):
        q_opt = rewards + np.where(term, 0.0, v_opt[nxt])
        q_rand = rewards + np.where(term, 0.0, v_rand[nxt])
        v_opt, v_rand = q_opt.max(1), q_rand.mean(1)
    # probability that a random episode achieves the optimal return (time-indexed DP over achieved value)
    opt = v_opt[0]
    v_t = [np.zeros(S)]
    for _ in range(horizon):  # v_t[h] = optimal value with h steps to go
        v_t.append((rewards + np.where(term, 0.0, v_t[-1][nxt])).max(1))
    p = np.ones(S)  # P(acting randomly from here with h steps left keeps return optimal)
    for h in range(1, horizon + 1):
        q = rewards + np.where(term, 0.0, v_t[h - 1][nxt])
        ok = np.isclose(q, v_t[h][:, None])
        p = (ok * np.where(term, 1.0, p[nxt])).mean(1)
    return opt, v_rand[0], p[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge", default=os.path.expanduser("~/data/bridge"))
    ap.add_argument("--out", default=os.path.expanduser("~/data/scaled"))
    a = ap.parse_args()
    print(f"{'MDP':48s} {'c':>5s} {'optimal':>8s} {'random':>8s} {'P(rand opt)':>12s}  shaping values")
    for base, shaped in EXPERIMENTS:
        b, F = shaping_term(a.bridge, base, shaped)
        for c in SCALES:
            name = f"{base.replace('-v0', '')}-{shaped}_c{c:g}"
            r = (b["rewards"] + c * F).astype(b["rewards"].dtype)  # Julia code expects float32
            out = os.path.join(a.out, name)
            os.makedirs(out, exist_ok=True)
            np.savez_compressed(os.path.join(out, "consolidated.npz"), transitions=b["transitions"], rewards=r)
            opt, rnd, p = returns(b["transitions"], r)
            print(f"{name:48s} {c:5g} {opt:8.3f} {rnd:8.3f} {p:12.3g}  {np.unique(np.round(c * F, 3))}")


if __name__ == "__main__":
    main()
