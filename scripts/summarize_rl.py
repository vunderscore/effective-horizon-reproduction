"""Summarize sample complexities from run_rl_check.sh logs.

A run counts as solved if the trainer printed its stopping message (median training
return reached the optimum) or the evaluation return reached the optimum; the sample
complexity is the last logged total_timesteps. Unsolved runs are censored (> cap).
"""
import glob
import os
import re
import statistics
import sys
from collections import defaultdict

out_dir = sys.argv[1]
results = defaultdict(list)
for log in sorted(glob.glob(os.path.join(out_dir, "*_seed*.log"))):
    name = os.path.basename(log)
    m = re.match(r"(PPO|DQN)_(.+)_seed(\d+)\.log$", name)
    if not m or not os.path.exists(log + ".done"):
        continue
    text = open(log).read()
    steps = [int(x) for x in re.findall(r"total_timesteps\s*\|\s*(\d+)", text)]
    solved = "Stopping training" in text or "New best mean reward" in text and re.search(
        r"mean_reward\s*\|\s*1(\.0+)?\s*\|", text
    )
    wall = open(log + ".done").read().strip()
    sc = steps[-1] if (solved and steps) else float("inf")
    results[(m.group(1), m.group(2))].append((int(m.group(3)), sc, wall))

for (algo, tag), runs in sorted(results.items()):
    runs.sort()
    scs = [r[1] for r in runs]
    med = statistics.median(scs) if scs else None
    print(f"{algo:3s} {tag:13s} n={len(runs)} median={med}  per-seed={scs}")
    print(f"    {[r[2] for r in runs]}")
for algo in ["PPO", "DQN"]:
    meds = [statistics.median([r[1] for r in v]) for (a, _), v in results.items() if a == algo and len(v) == 5]
    if meds:
        print(f"==> {algo} sample complexity (min over hyperparams of median over 5 seeds): {min(meds)}")
