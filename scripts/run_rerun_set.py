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
    python scripts/run_rerun_set.py --extra                 # optional follow-up tests (110 runs)
    python scripts/run_rerun_set.py --bridge-shaped         # set A: authors' shaped versions of our tasks (600 runs)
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
# Optional follow-up tests (added 19 Nov 2026). Each entry: (env, extra args, directory, algorithms, output folder)
#  - Claim 3 "bumps" sweep: ideal potential + noise of sd 0.01 / 0.03 / 0.05 on DoorKey-6x6, DQN only (30 runs)
#  - Claim 4 trap distance: corridor M with the decoy 5 or 8 cells behind the start, Sparse + Trap (80 runs)
EXTRA_SET = ([("MiniGrid-DoorKey-6x6-v0", ["--shaping-kind", k], f"MiniGrid-DoorKey-6x6-v0_{k}", ["DQN"], "shaping")
              for k in ["pbrs_noisy001", "pbrs_noisy003", "pbrs_noisy005"]]
             + [(f"MiniGrid-EHRCorridor{l}-{r}-v0", [], f"MiniGrid-EHRCorridor{l}-{r}-v0", ["PPO", "DQN"], "custom")
                for l in ["Md5", "Md8"] for r in ["Sparse", "Trap"]])
# Set A (added 28 Nov 2026): the authors' own shaped versions (BRIDGE "reward_shaping" MDPs) of every base task
# for which we already have unshaped runs: the 12 rerun tasks (results/reruns) and DoorKey-6x6 (results/shaping,
# c = 0). DoorKey-6x6-OpenDoorsPickupShaped and LavaCrossingS9N1-DistanceShaped are left out: they were already
# run at c = 1 in the dose-response set. 30 MDPs; each runs exactly as the authors' env (no rescaling).
BRIDGE_SHAPED_BASES = RERUN_ENVS + ["MiniGrid-DoorKey-6x6-v0"]
BRIDGE_SHAPED_DONE = ["MiniGrid-DoorKey-6x6-OpenDoorsPickupShaped-v0", "MiniGrid-LavaCrossingS9N1-DistanceShaped-v0"]


def bridge_shaped_envs():
    """The set-A MDPs from data/summary.csv, quickest first (by the dataset's slower algorithm), so that whole
    MDPs finish early and the long, probably unsolved ones (dataset: never solved) run last."""
    import pandas as pd
    d = pd.read_csv(os.path.join(REPO_ROOT, "data", "summary.csv"), index_col=0)
    s = d[(d.type == "reward_shaping") & d.base_mdp_name.isin(BRIDGE_SHAPED_BASES) & ~d.mdp_name.isin(BRIDGE_SHAPED_DONE)]
    cost = s[["sample_complexity_ppo", "sample_complexity_dqn"]].max(axis=1)
    return list(s.assign(cost=cost).sort_values(["cost", "mdp_name"]).mdp_name)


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
    p.add_argument("--extra", action="store_true",
                   help="run the optional follow-up tests (EXTRA_SET; writes to results/shaping and results/custom)")
    p.add_argument("--bridge-shaped", action="store_true",
                   help="run set A: the authors' shaped versions of our tasks (30 MDPs, 600 runs, results/shaping_bridge)")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    a.out = a.out or os.path.join(REPO_ROOT, "results",
                                  "shaping_bridge" if a.bridge_shaped else "custom" if a.custom
                                  else "shaping" if (a.shaping or a.kinds) else "reruns")

    # each job: (env, extra args, directory name, algorithms, output folder)
    if a.bridge_shaped:
        jobs = [(e, [], e, a.algos, a.out) for e in bridge_shaped_envs()]
    elif a.extra:
        jobs = [(e, x, d, algos, os.path.join(REPO_ROOT, "results", o)) for e, x, d, algos, o in EXTRA_SET]
    elif a.custom:
        jobs = [(e, [], e.replace("EHR/", ""), a.algos, a.out) for e in CUSTOM_SET]
    elif a.kinds:
        jobs = [(e, ["--shaping-kind", k], f"{e}_{k}", a.algos, a.out) for e, k in SHAPING_KINDS]
    elif a.shaping:
        jobs = [(e, ["--shaping-scale", str(c), "--optimal-return", str(opt)], f"{e}_c{c:g}", a.algos, a.out)
                for e, c, opt in SHAPING_SET]
    else:
        jobs = [(e, [], e, a.algos, a.out) for e in a.envs]
    todo = []
    for env, extra, env_dir, algos, out in jobs:
        for seed in a.seeds:
            for algo in algos:
                for flag, value, label in SETTINGS[algo]:
                    if not finished(os.path.join(out, env_dir, f"{algo}_{label}_seed{seed}")):
                        todo.append((env, algo, seed, flag, value, label, extra, env_dir, out))
    outs = sorted({t[8] for t in todo}) or [a.out]
    print(f"{len(todo)} runs to do, {a.jobs} in parallel, output in {', '.join(outs)}", flush=True)
    if a.dry_run:
        for t in todo:
            print("  ", t[7], *t[1:3], t[5])
        return

    for o in outs:
        os.makedirs(os.path.join(o, "_logs"), exist_ok=True)
    env_vars = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONWARNINGS="ignore")

    def run(t):
        env, algo, seed, flag, value, label, extra, env_dir, out = t
        cmd = [sys.executable, os.path.join(REPO_ROOT, "scripts", "train_logged.py"), "--algo", algo,
               "--env", env, "--seed", str(seed), flag, value, "--out", out, *extra]
        with open(os.path.join(out, "_logs", f"{env_dir.replace('EHR/', '')}_{algo}_{label}_seed{seed}.log"), "w") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env_vars)
        return t, rc

    t0, done = time.time(), 0
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        for fut in as_completed([pool.submit(run, t) for t in todo]):
            (_, algo, seed, _, _, label, _, env, _), rc = fut.result()
            done += 1
            status = "done" if rc == 0 else f"FAILED (exit {rc}, see _logs)"
            print(f"[{done}/{len(todo)}, {(time.time() - t0) / 3600:.1f} h] {status}: {env} {algo} {label} seed {seed}", flush=True)

    for o in outs:
        subprocess.call([sys.executable, os.path.join(REPO_ROOT, "scripts", "score_runs.py"), o],
                        stdout=open(os.path.join(o, "scores.txt"), "w"), stderr=subprocess.STDOUT)
    print("Scores written to " + ", ".join(os.path.join(o, 'scores.txt') for o in outs))


if __name__ == "__main__":
    main()
