"""Run the rerun set for Claims 1 and 2a with scripts/train_logged.py, in parallel.

Default: 12 MiniGrid MDPs x {PPO n_steps 128, 1280; DQN eps decay 500k, 5M} x 5 seeds
= 240 runs. Finished runs (with a meta.json) are skipped, so it is safe to stop
(Ctrl+C) and start again. Works on Windows, macOS and Linux.

Usage (from the repo root, with the Python environment from setup/SETUP.md active):
    python scripts/run_rerun_set.py                     # everything, one job per CPU core minus 2
    python scripts/run_rerun_set.py --jobs 8
    python scripts/run_rerun_set.py --envs MiniGrid-DoorKey-8x8-v0 --seeds 0 1 --algos PPO
    python scripts/run_rerun_set.py --dry-run           # only list what would run
"""
import argparse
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
SETTINGS = {"PPO": [("--n-steps", "128", "nsteps128"), ("--n-steps", "1280", "nsteps1280")],
            "DQN": [("--eps-decay-steps", "500000", "epsdecay500000"), ("--eps-decay-steps", "5000000", "epsdecay5000000")]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--envs", nargs="+", default=RERUN_ENVS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--algos", nargs="+", default=["PPO", "DQN"], choices=["PPO", "DQN"])
    p.add_argument("--out", default=os.path.join(REPO_ROOT, "results", "reruns"))
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    todo = []
    for env in a.envs:
        for seed in a.seeds:
            for algo in a.algos:
                for flag, value, label in SETTINGS[algo]:
                    if not os.path.exists(os.path.join(a.out, env, f"{algo}_{label}_seed{seed}", "meta.json")):
                        todo.append((env, algo, seed, flag, value, label))
    print(f"{len(todo)} runs to do, {a.jobs} in parallel, output in {a.out}", flush=True)
    if a.dry_run:
        for t in todo:
            print("  ", *t[:3], t[5])
        return

    log_dir = os.path.join(a.out, "_logs")
    os.makedirs(log_dir, exist_ok=True)
    env_vars = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONWARNINGS="ignore")

    def run(t):
        env, algo, seed, flag, value, label = t
        cmd = [sys.executable, os.path.join(REPO_ROOT, "scripts", "train_logged.py"), "--algo", algo,
               "--env", env, "--seed", str(seed), flag, value, "--out", a.out]
        with open(os.path.join(log_dir, f"{env}_{algo}_{label}_seed{seed}.log"), "w") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env_vars)
        return t, rc

    t0, done = time.time(), 0
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        for fut in as_completed([pool.submit(run, t) for t in todo]):
            (env, algo, seed, _, _, label), rc = fut.result()
            done += 1
            status = "done" if rc == 0 else f"FAILED (exit {rc}, see _logs)"
            print(f"[{done}/{len(todo)}, {(time.time() - t0) / 3600:.1f} h] {status}: {env} {algo} {label} seed {seed}", flush=True)

    subprocess.call([sys.executable, os.path.join(REPO_ROOT, "scripts", "score_runs.py"), a.out],
                    stdout=open(os.path.join(a.out, "scores.txt"), "w"), stderr=subprocess.STDOUT)
    print(f"Scores written to {os.path.join(a.out, 'scores.txt')}")


if __name__ == "__main__":
    main()
