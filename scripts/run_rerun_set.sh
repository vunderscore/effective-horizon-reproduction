#!/usr/bin/env bash
# Run the full rerun set for Claims 1 and 2a with scripts/train_logged.py:
#   12 MiniGrid MDPs x {PPO n_steps 128, 1280; DQN eps decay 500k, 5M} x 5 seeds = 240 runs.
# Runs JOBS trainings in parallel (default: number of CPU cores), one thread each.
# Finished runs (with a meta.json) are skipped, so the script can be restarted safely.
#
# Usage (from the repo root, with the Python environment from setup/SETUP.md active):
#   scripts/run_rerun_set.sh                  # everything
#   JOBS=8 scripts/run_rerun_set.sh           # 8 runs at a time
#   ENVS="MiniGrid-DoorKey-8x8-v0" scripts/run_rerun_set.sh   # a subset
#   SEEDS="0 1" ALGOS="PPO" scripts/run_rerun_set.sh
set -u
cd "$(dirname "$0")/.."
OUT=${OUT:-results/reruns}
JOBS=${JOBS:-$(nproc)}
SEEDS=${SEEDS:-"0 1 2 3 4"}
ALGOS=${ALGOS:-"PPO DQN"}
ENVS=${ENVS:-"MiniGrid-Empty-5x5-v0 MiniGrid-MultiRoom-N2-S4-v0 MiniGrid-Empty-8x8-v0 MiniGrid-LavaGapS6-v0
MiniGrid-DoorKey-5x5-v0 MiniGrid-SimpleCrossingS9N1-v0 MiniGrid-KeyCorridorS3R1-v0 MiniGrid-Unlock-v0
MiniGrid-ObstructedMaze-1Dl-v0 MiniGrid-FourRooms-v0 MiniGrid-DoorKey-8x8-v0 MiniGrid-Empty-16x16-v0"}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

jobs_file=$(mktemp)
for env in $ENVS; do
  for seed in $SEEDS; do
    for algo in $ALGOS; do
      if [ "$algo" = PPO ]; then
        for ns in 128 1280; do
          [ -f "$OUT/$env/PPO_nsteps${ns}_seed${seed}/meta.json" ] || echo "--algo PPO --env $env --seed $seed --n-steps $ns"
        done
      else
        for ed in 500000 5000000; do
          [ -f "$OUT/$env/DQN_epsdecay${ed}_seed${seed}/meta.json" ] || echo "--algo DQN --env $env --seed $seed --eps-decay-steps $ed"
        done
      fi
    done
  done
done > "$jobs_file"

echo "$(wc -l < "$jobs_file") runs to do, $JOBS in parallel, output in $OUT"
mkdir -p "$OUT/_logs"
# shellcheck disable=SC2016
xargs -P "$JOBS" -L 1 sh -c 'name=$(echo "$@" | tr " " "_" | tr -d "-"); python -W ignore scripts/train_logged.py "$@" --out '"$OUT"' > '"$OUT"'/_logs/$name.log 2>&1 && echo "done: $*" || echo "FAILED: $*"' _ < "$jobs_file"
rm -f "$jobs_file"
python scripts/score_runs.py "$OUT" > "$OUT/scores.txt" && echo "Scores written to $OUT/scores.txt"
