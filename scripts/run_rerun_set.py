"""Run the rerun set for Claims 1 and 2a with scripts/train_logged.py, in parallel.

Default: 12 MiniGrid MDPs x {PPO n_steps 128, 1280; DQN eps decay 500k, 5M} x 5 seeds
= 240 runs. Finished runs (with a meta.json and no recorded error) are skipped, so it is safe to stop
(Ctrl+C) and start again. Works on Windows, macOS and Linux.

Usage (from the repo root, with the Python environment from setup/SETUP.md active):
    python scripts/run_rerun_set.py                     # everything, one job per CPU core minus 2
    python scripts/run_rerun_set.py --jobs 8
    python scripts/run_rerun_set.py --envs MiniGrid-DoorKey-8x8-v0 --seeds 0 1 --algos PPO
    python scripts/run_rerun_set.py --dry-run           # only list what would run
    python scripts/run_rerun_set.py --shaping --algos DQN   # Claim 3 dose-response set instead
    python scripts/run_rerun_set.py --kinds                 # Claim 3 shaping-kinds set (160 runs)
    python scripts/run_rerun_set.py --custom                # Claim 4 custom-task set (540 runs)
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RERUN_ENVS = [
    "MiniGrid-Empty-5x5-v0", "MiniGrid-MultiRoom-N2-S4-v0", "MiniGrid-Empty-8x8-v0", "MiniGrid-LavaGapS6-v0",
    "MiniGrid-DoorKey-5x5-v0", "MiniGrid-SimpleCrossingS9N1-v0", "MiniGrid-KeyCorridorS3R1-v0", "MiniGrid-Unlock-v0",
    "MiniGrid-ObstructedMaze-1Dl-v0", "MiniGrid-FourRooms-v0", "MiniGrid-DoorKey-8x8-v0", "MiniGrid-Empty-16x16-v0",
]
# Claim 3 dose-response: (shaped env, shaping strength c, exact optimal return), from
# results/scaled_shaping/output.txt (analysis/scaled_shaping_summary.py).
SHAPING_SET = [
    ("MiniGrid-DoorKey-6x6-OpenDoorsPickupShaped-v0", c, opt)
    for c, opt in [(-1, 0.8), (0, 1.0), (0.5, 1.2), (1, 1.4), (2, 1.8)]
] + [
    ("MiniGrid-LavaCrossingS9N1-DistanceShaped-v0", c, opt)
    for c, opt in [(0, 1.0), (0.5, 1.65), (1, 2.3), (2, 3.6)]
]
# Claim 3, step 4: other shaping kinds on the base envs (analysis/build_shaping_kinds.py); the trainer works out
# the exact optimal return itself.
SHAPING_KINDS = [(e, k) for e in ["MiniGrid-DoorKey-6x6-v0", "MiniGrid-LavaCrossingS9N1-v0"]
                 for k in ["pbrs_true", "pbrs_line", "pbrs_noisy", "step_penalty"]]
# Claim 4: our own tasks (scripts/custom_envs.py). 9 corridor tasks (3 layouts x Sparse/Coins/Trap) and
# 9 Figure 2 toy tasks (sparse/dense/delayed x T = 5, 10, 20, A = 4), as built and with shuffled action labels.
CUSTOM_SET = ([f"MiniGrid-EHRCorridor{l}-{r}-v0" for l in "SML" for r in ["Sparse", "Coins", "Trap"]]
              + [f"EHR/{v}_{k}_T{t}_A4-v0" for v in ["fig2", "fig2shuf"]
                 for k in ["sparse", "dense", "delayed"] for t in [5, 10, 20]])
SETTINGS = {"PPO": [("--n-steps", "128", "nsteps128"), ("--n-steps", "1280", "nsteps1280")],
            "DQN": [("--eps-decay-steps", "500000", "epsdecay500000"), ("--eps-decay-steps", "5000000", "epsdecay5000000")]}


def finished(run_dir):
    """True if the run ended normally. Crashed runs (meta.json with an "error" entry) are run again."""
    p = os.path.join(run_dir, "meta.json")
    if not os.path.exists(p):
        return False
    with open(p) as fh:
        return "error" not in json.load(fh)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--envs", nargs="+", default=RERUN_ENVS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--algos", nargs="+", default=["PPO", "DQN"], choices=["PPO", "DQN"])
    p.add_argument("--out", default=None, help="default: results/reruns (results/shaping with --shaping)")
    p.add_argument("--shaping", action="store_true", help="run the Claim 3 dose-response set (SHAPING_SET)")
    p.add_argument("--kinds", action="store_true", help="run the Claim 3 shaping-kinds set (SHAPING_KINDS)")
    p.add_argument("--custom", action="store_true", help="run the Claim 4 custom-task set (CUSTOM_SET)")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    a.out = a.out or os.path.join(REPO_ROOT, "results",
                                  "custom" if a.custom else "shaping" if (a.shaping or a.kinds) else "reruns")

    # each job: (env, extra args, directory name)
    if a.custom:
        jobs = [(e, [], e.replace("EHR/", "")) for e in CUSTOM_SET]
    elif a.kinds:
        jobs = [(e, ["--shaping-kind", k], f"{e}_{k}") for e, k in SHAPING_KINDS]
    elif a.shaping:
        jobs = [(e, ["--shaping-scale", str(c), "--optimal-return", str(opt)], f"{e}_c{c:g}") for e, c, opt in SHAPING_SET]
    else:
        jobs = [(e, [], e) for e in a.envs]
    todo = []
    for env, extra, env_dir in jobs:
        for seed in a.seeds:
            for algo in a.algos:
                for flag, value, label in SETTINGS[algo]:
                    if not finished(os.path.join(a.out, env_dir, f"{algo}_{label}_seed{seed}")):
                        todo.append((env, algo, seed, flag, value, label, extra, env_dir))
    print(f"{len(todo)} runs to do, {a.jobs} in parallel, output in {a.out}", flush=True)
    if a.dry_run:
        for t in todo:
            print("  ", t[7], *t[1:3], t[5])
        return

    log_dir = os.path.join(a.out, "_logs")
    os.makedirs(log_dir, exist_ok=True)
    env_vars = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONWARNINGS="ignore")

    def run(t):
        env, algo, seed, flag, value, label, extra, env_dir = t
        cmd = [sys.executable, os.path.join(REPO_ROOT, "scripts", "train_logged.py"), "--algo", algo,
               "--env", env, "--seed", str(seed), flag, value, "--out", a.out, *extra]
        with open(os.path.join(log_dir, f"{env_dir}_{algo}_{label}_seed{seed}.log"), "w") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env_vars)
        return t, rc

    t0, done = time.time(), 0
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        for fut in as_completed([pool.submit(run, t) for t in todo]):
            (_, algo, seed, _, _, label, _, env), rc = fut.result()
            done += 1
            status = "done" if rc == 0 else f"FAILED (exit {rc}, see _logs)"
            print(f"[{done}/{len(todo)}, {(time.time() - t0) / 3600:.1f} h] {status}: {env} {algo} {label} seed {seed}", flush=True)

    subprocess.call([sys.executable, os.path.join(REPO_ROOT, "scripts", "score_runs.py"), a.out],
                    stdout=open(os.path.join(a.out, "scores.txt"), "w"), stderr=subprocess.STDOUT)
    print(f"Scores written to {os.path.join(a.out, 'scores.txt')}")


if __name__ == "__main__":
    main()
