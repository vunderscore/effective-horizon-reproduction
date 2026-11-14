"""Platform-independent key for a BRIDGE MiniGrid state.

The BRIDGE StateWrapper pickles the state, and the pickle depends on numpy's default integer type: on Windows
with numpy 1.x, LavaCrossing's start `agent_pos` is an int32 array, on Linux an int64 array. Same state, different
bytes, so a sha1 of the raw pickle does not match across platforms (found 14 Nov 2026: all 80 LavaCrossing
shaping-kind runs on the Windows laptop failed the lookup). This key first converts every numpy number or array
to plain Python ints, so it depends only on the state's content.
"""
import hashlib
import pickle

import numpy as np


def _canon(x):
    if isinstance(x, np.ndarray):
        return ("nd", tuple(int(s) for s in x.shape), tuple(int(v) for v in x.ravel().tolist()))
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, dict):
        return ("dict", tuple(sorted(((_canon(k), _canon(v)) for k, v in x.items()), key=repr)))
    if isinstance(x, (list, tuple)):
        return tuple(_canon(v) for v in x)
    return x


def state_key(state_bytes: bytes) -> str:
    """Hex text (not bytes: numpy byte-string arrays drop trailing zero bytes)."""
    return hashlib.sha1(repr(_canon(pickle.loads(state_bytes))).encode()).hexdigest()
