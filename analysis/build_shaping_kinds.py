"""Claim 3, step 4: build MDPs with other, standard kinds of reward shaping, so that H can be computed exactly.

For each base MDP (DoorKey-6x6, LavaCrossingS9N1) and each shaping kind:
  pbrs_true    potential-based shaping (Ng et al. 1999) with Phi = -kappa * (true number of steps to the goal,
               walls, key and door included; computed by backward search on the exact transition graph)
  pbrs_line    the same, but Phi uses the authors' straight-line distance (walls ignored), i.e. the potential
               behind their DistanceShaped MDPs -- a misleading but still policy-safe potential
  pbrs_noisy   pbrs_true plus Gaussian noise on Phi (sd 0.1, fixed seed): a lower-quality potential
  step_penalty -0.01 per step, MiniGrid's usual way of rewarding speed
  pbrs_noisy001/003/005  bumps sweep: pbrs_true plus the same noise pattern with sd 0.01 / 0.03 / 0.05
Potential-based kinds use F = Phi(s') - Phi(s) (gamma = 1, the objective H and the paper use; the authors' own
shaping also uses gamma = 1), with Phi = 0 when the episode ends (Grzes 2017), so the undiscounted optimal
policy cannot change. (With gamma = 0.99 inside F, the undiscounted return would pay -0.01 * Phi per step and
reward dawdling far from the goal, which changes the optimal policy H is computed for.) kappa is set per game so that
the potential rises by 0.4 from start to goal, the same total as the authors' key + door bonus on DoorKey.

Writes <out>/<game>-<kind>/consolidated.npz (for the authors' Julia code) and, for training, the potentials
keyed by the exact environment state to
data/shaping_potentials/<game>.npz: `state_key` (platform-independent hex text, scripts/state_keys.py; used for
training) and `state_sha1` (sha1 of the raw pickle as bytes; matches only on the platform that built it, and numpy drops
trailing zero bytes, so do not use it for lookups). Prints optimal return, random return and P(random optimal) per MDP.

Usage (from the repo root):
    python analysis/build_shaping_kinds.py [--bridge ~/data/bridge] [--out ~/data/kinds]
"""
import argparse
import hashlib
import os
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from build_scaled_shaping import returns  # noqa: E402
from state_keys import state_key  # noqa: E402

GAMES = ["MiniGrid-DoorKey-6x6-v0", "MiniGrid-LavaCrossingS9N1-v0"]
GAMMA, RISE, NOISE_SD, STEP_PENALTY = 1.0, 0.4, 0.1, 0.01
BUMP_SDS = [0.01, 0.03, 0.05]  # bumps sweep: pbrs_noisy001 / 003 / 005


def graph_distance(tr, R):
    """Fewest steps from each state to a goal-reaching transition (terminal with positive reward)."""
    S = len(tr)
    d = np.full(S, np.inf)
    preds = [[] for _ in range(S)]
    for s in range(S):
        for n in tr[s]:
            if n >= 0:
                preds[n].append(s)
    q = deque()
    for s in range(S):
        if ((tr[s] < 0) & (R[s] > 0.5)).any():
            d[s] = 1
            q.append(s)
    while q:
        n = q.popleft()
        for s in preds[n]:
            if d[s] == np.inf:
                d[s] = d[n] + 1
                q.append(s)
    return d


def line_distance(game, states, lengths):
    """The authors' straight-line distance (no walls) for every tabular state, by restoring it in the real env."""
    import gymnasium as gym
    import effective_horizon  # noqa: F401
    from effective_horizon.envs.minigrid import get_distance_to_nearest_goal
    env = gym.make(f"BRIDGE/{game}")
    env.reset(seed=0)
    w = env
    while not hasattr(w, "set_state"):
        w = w.env
    out = np.zeros(len(lengths))
    for i in range(len(lengths)):
        w.set_state(states[i, : lengths[i]].tobytes())
        dist = get_distance_to_nearest_goal(env.unwrapped)
        out[i] = np.nan if dist is None else dist
    return out


def discounted_policy_reaches_goal(tr, r, Rbase, gamma=0.99, T=100):
    nxt, term = np.maximum(tr, 0), tr < 0
    V, pol = np.zeros(len(tr)), []
    for _ in range(T):
        Q = r + gamma * np.where(term, 0, V[nxt])
        pol.append(Q.argmax(1))
        V = Q.max(1)
    s = 0
    for t in range(T):
        a = pol[T - 1 - t][s]
        if tr[s, a] < 0:
            return bool(Rbase[s, a] > 0.5)
        s = tr[s, a]
    return False


def pbrs(tr, phi):
    nxt, term = np.maximum(tr, 0), tr < 0
    return np.where(term, -phi[:, None], GAMMA * phi[nxt] - phi[:, None])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge", default=os.path.expanduser("~/data/bridge"))
    ap.add_argument("--out", default=os.path.expanduser("~/data/kinds"))
    a = ap.parse_args()
    os.makedirs("data/shaping_potentials", exist_ok=True)
    print(f"{'MDP':52s} {'optimal':>8s} {'random':>8s} {'P(rand opt)':>12s}  notes")
    for game in GAMES:
        z = np.load(os.path.join(a.bridge, "mdps", game, "consolidated.npz"))
        tr, R = z["transitions"].astype(np.int64), z["rewards"].astype(np.float64)
        d = graph_distance(tr, R)
        reach = np.isfinite(d)
        d_fill = np.where(reach, d, d[reach].max() + 1)
        dl = line_distance(game, z["states"], z["state_lengths"])
        dl = np.where(np.isnan(dl), np.nanmax(dl), dl)
        phi = {
            "true": -RISE / d_fill[0] * (d_fill - 1),  # 0 one step before the goal, -RISE*(d0-1)/d0 at the start
            "line": -RISE / max(dl[0], 1) * dl,
        }
        z_noise = np.random.default_rng(0).standard_normal(len(tr))  # same draws as normal(0, sd) with this seed
        phi["noisy"] = phi["true"] + NOISE_SD * z_noise
        # Bumps sweep (added 19 Nov 2026, Claim 3 optional test): the same noise pattern at smaller sizes.
        for sd in BUMP_SDS:
            phi[f"noisy{round(sd * 100):03d}"] = phi["true"] + sd * z_noise
        kinds = {f"pbrs_{k}": R + pbrs(tr, p) for k, p in phi.items()}
        kinds["step_penalty"] = R - STEP_PENALTY
        keys = np.array([hashlib.sha1(z["states"][i, : z["state_lengths"][i]].tobytes()).digest()
                         for i in range(len(tr))])
        # hex text, not bytes: numpy's fixed-length byte strings drop trailing zero bytes (1 key in 256)
        ckeys = np.array([state_key(z["states"][i, : z["state_lengths"][i]].tobytes()) for i in range(len(tr))])
        assert len(set(ckeys.tolist())) == len(tr), "platform-independent state keys are not unique"
        np.savez_compressed(f"data/shaping_potentials/{game.replace('-v0', '')}.npz", state_sha1=keys, state_key=ckeys,
                            graph_distance=d_fill, step_penalty=STEP_PENALTY,
                            **{f"phi_{k}": v for k, v in phi.items()})
        for kind, r in kinds.items():
            name = f"{game.replace('-v0', '')}-{kind}"
            os.makedirs(os.path.join(a.out, name), exist_ok=True)
            np.savez_compressed(os.path.join(a.out, name, "consolidated.npz"),
                                transitions=z["transitions"], rewards=r.astype(np.float32))
            opt, rnd, p = returns(tr, r.astype(np.float32))
            note = (f"start distance {d[0]:.0f} steps (straight line {dl[0]:.0f}); "
                    f"gamma=0.99 optimal policy reaches goal: {discounted_policy_reaches_goal(tr, r, R)}")
            print(f"{name:52s} {opt:8.3f} {rnd:8.3f} {p:12.3g}  {note}")


if __name__ == "__main__":
    main()
