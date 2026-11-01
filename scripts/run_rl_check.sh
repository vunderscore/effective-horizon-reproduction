#!/usr/bin/env bash
# Small PPO/DQN check following the paper's protocol (Appendix F):
#   5 seeds x 2 hyperparameter settings per algorithm, gamma=0.99 for MiniGrid,
#   sample complexity = median over seeds, then min over hyperparameter settings.
# Deviation: training budget capped (CAP below) instead of 5M steps.
# Usage: scripts/run_rl_check.sh ENV CAP   (runs 2 jobs in parallel; finished runs are skipped)
# Example: scripts/run_rl_check.sh BRIDGE/MiniGrid-Empty-5x5-v0 500000
set -u
ENV=$1; CAP=$2
# Paths (override with env vars): authors' repo, Python venv, output folder.
export EH_CODE=${EH_CODE:-$HOME/effective-horizon}
export EH_VENV=${EH_VENV:-$HOME/eh-venv}
OUT=${EH_RL_OUT:-$PWD/results/rl_check}/$(echo $ENV | tr '/' '_')
mkdir -p $OUT
jobs=()
for seed in 0 1 2 3 4; do
  for ns in 128 1280; do jobs+=("PPO n_steps=$ns $seed algo_args.n_steps=$ns"); done
  for ef in 0.1 1; do jobs+=("DQN expl=$ef $seed algo_args.exploration_fraction=$ef algo_args.learning_starts=0"); done
done
printf '%s\n' "${jobs[@]}" | xargs -P 2 -I{} bash -c '
  set -- {}; algo=$1; tag=$2; seed=$3; shift 3
  log='"$OUT"'/${algo}_${tag}_seed${seed}.log
  [ -f "$log.done" ] && exit 0
  cd $EH_CODE && . $EH_VENV/bin/activate && export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  start=$(date +%s)
  python -W ignore -m effective_horizon.sb3.train with algo=$algo env_name='"$ENV"' \
    gamma=0.99 seed=$seed timesteps='"$CAP"' stop_on_eval_reward=1 "$@" \
    log_dir='"$OUT"'/logs > $log 2>&1
  echo "exit=$? wall=$(( $(date +%s)-start ))s" > $log.done
'
echo ALL_DONE $ENV
