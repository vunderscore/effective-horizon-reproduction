"""Check that training-time shaping (scripts/train_logged.py KindShaping) equals the tabular shaping-kind MDPs.

For every tabular state and every action: restore the state in the real environment, step, and compare
(1) the next state's key with the tabular next state, (2) the shaped reward with the tabular reward.
Done twice: as stored, and with every numpy integer array in the state cast to int32, which is how the state looks
on Windows with numpy 1.x (the platform of our laptop runs). Added 14 Nov 2026 after two lookup bugs
(platform-dependent pickle bytes; numpy dropping trailing zero bytes of keys).

Usage (from the repo root, needs ~/data/bridge and ~/data/kinds):
    python analysis/check_shaping_kinds_wrapper.py > results/shaping_kinds/wrapper_check.txt
"""
import os
import pickle
import sys

import gymnasium as gym
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from state_keys import state_key  # noqa: E402
from train_logged import KindShaping  # noqa: E402

GAMES = ["MiniGrid-DoorKey-6x6", "MiniGrid-LavaCrossingS9N1"]
KINDS = ["pbrs_true", "pbrs_line", "pbrs_noisy", "pbrs_noisy001", "pbrs_noisy003", "pbrs_noisy005", "step_penalty"]


def as_windows(state_bytes):
    d = pickle.loads(state_bytes)
    for k, v in d.items():
        if isinstance(v, np.ndarray) and v.dtype == np.int64:
            d[k] = v.astype(np.int32)
    return pickle.dumps(d)


def main():
    import effective_horizon  # noqa: F401
    bridge, kinds_dir = os.path.expanduser("~/data/bridge"), os.path.expanduser("~/data/kinds")
    all_ok = True
    for game in GAMES:
        z = np.load(os.path.join(bridge, "mdps", game + "-v0", "consolidated.npz"))
        tr = z["transitions"]
        S = [z["states"][i, : z["state_lengths"][i]].tobytes() for i in range(len(tr))]
        index = {str(k): i for i, k in enumerate(np.load(f"data/shaping_potentials/{game}.npz")["state_key"])}
        for kind in KINDS:
            R = np.load(os.path.join(kinds_dir, f"{game}-{kind}", "consolidated.npz"))["rewards"]
            env = KindShaping(gym.make(f"BRIDGE/{game}-v0"), game + "-v0", kind)
            env.reset(seed=0)
            for mode in ["as stored", "Windows int32"]:
                n = bad_next = bad_key = 0
                err = 0.0
                for s in range(len(tr)):
                    b = S[s] if mode == "as stored" else as_windows(S[s])
                    for a in range(tr.shape[1]):
                        env.state_env.set_state(b)
                        env.k = env._key()
                        if env.k not in index:
                            bad_key += 1
                            continue
                        _, r, term, trunc, _ = env.step(a)
                        n += 1
                        err = max(err, abs(r - R[s, a]))
                        if not term and index.get(env._key(), -2) != tr[s, a]:
                            bad_next += 1
                ok = bad_key == 0 and bad_next == 0 and err < 1e-6
                all_ok &= ok
                print(f"{game:26s} {kind:13s} {mode:13s}: {n:5d} transitions, state not found {bad_key}, "
                      f"wrong next state {bad_next}, max |reward - tabular| {err:.1e}  {'OK' if ok else 'FAIL'}")
    print("\nALL OK" if all_ok else "\nSOME CHECKS FAILED")


if __name__ == "__main__":
    main()
