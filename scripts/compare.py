"""Compare our recomputed MDP analysis against the authors' saved outputs.

Usage: python scripts/compare.py MDP_NAME [MDP_NAME ...]
"""
import json
import math
import os
import sys

# Authors' saved outputs and our recomputed outputs (override with env vars).
REPO = os.environ.get("EH_REPO_MDPS", os.path.expanduser("~/effective-horizon/data/mdps"))
OURS = os.environ.get("EH_OURS", "results/analysis_check")


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        else:
            out[key] = v
    return out


def same(a, b, rtol=1e-6):
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y, rtol) for x, y in zip(a, b))
    if a is None or b is None:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isinf(a) or math.isinf(b):
            return a == b
        return abs(a - b) <= rtol * max(1.0, abs(a), abs(b))
    return a == b


for name in sys.argv[1:]:
    print(f"=== {name}")
    for fname in ["consolidated_analyzed.json", "consolidated_gorp_bounds.json"]:
        theirs = flat(json.load(open(f"{REPO}/{name}/{fname}")))
        ours = flat(json.load(open(f"{OURS}/{name}/{fname}")))
        keys = sorted(theirs)
        n_match = sum(same(theirs[k], ours.get(k)) for k in keys)
        print(f"  {fname}: {n_match}/{len(keys)} fields match")
        for k in keys:
            if not same(theirs[k], ours.get(k)):
                t, o = theirs[k], ours.get(k)
                if isinstance(t, list):
                    t, o = f"list[{len(t)}]", f"list[{len(o) if o else 0}]"
                print(f"    DIFF {k}: authors={t}  ours={o}")
        extra = sorted(set(ours) - set(theirs))
        if extra:
            print(f"    (extra fields only in ours: {extra})")
