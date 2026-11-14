"""Mark runs that crashed before 14 Nov 2026 so they are rerun and not scored.

Before that date, train_logged.py wrote meta.json even when a run crashed, so a crashed run looked like a
finished, unsolved one. This scans <results>/_logs/*.log for a Python traceback and adds an "error" entry to the
matching run's meta.json. run_rerun_set.py then runs it again and score_runs.py skips it. Standard library only.

Usage (from the repo root): python scripts/mark_crashed_runs.py results/shaping
"""
import glob
import json
import os
import re
import sys


def main(root):
    n = 0
    for log in sorted(glob.glob(os.path.join(root, "_logs", "*.log"))):
        with open(log, errors="replace") as fh:
            text = fh.read()
        if "Traceback (most recent call last)" not in text:
            continue
        m = re.match(r"^(.*)_((?:PPO|DQN)_[^_]+_seed\d+)\.log$", os.path.basename(log))
        meta_path = os.path.join(root, m.group(1), m.group(2), "meta.json") if m else None
        last = text.strip().splitlines()[-1][:300]
        if meta_path and os.path.exists(meta_path):
            with open(meta_path) as fh:
                meta = json.load(fh)
            if "error" not in meta:
                meta["error"] = last
                with open(meta_path, "w") as fh:
                    json.dump(meta, fh, indent=2)
                n += 1
                print(f"marked: {m.group(1)}/{m.group(2)}  ({last[:80]})")
        else:
            print(f"crashed before writing meta.json (will run anyway): {os.path.basename(log)}")
    print(f"{n} runs marked as crashed")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "shaping"))
