#!/usr/bin/env bash
# Compute k-QVI, EPW and the effective-horizon bound (k = 1) with the authors' Julia code for
# the scaled-shaping MDPs built by analysis/build_scaled_shaping.py.
#
# Usage: EH_CODE=~/effective-horizon JULIA=~/jl/bin/julia JOBS=2 analysis/run_scaled_shaping_julia.sh [~/data/scaled] [pattern]
#   pattern (optional) limits which versions run, e.g. 'DoorKey-8x8'. Default: LavaCrossing and DoorKey-6x6.
#
# c = 0 and c = 1 are skipped: they are the dataset's own base and shaped MDPs, so their values come
# from data/summary.csv (we checked c = 0 for DoorKey-6x6: identical, H = 4.9807).
# Run time: the bound is a 16-step search; each step takes ~6 min on DoorKey-6x6 (1,300 states),
# seconds on LavaCrossing (172 states), and probably over an hour on DoorKey-8x8 (9,244 states).
# Versions that already have consolidated_gorp_bounds.json are skipped, so the script can be restarted.
set -u
SCALED=${1:-$HOME/data/scaled}
PATTERN=${2:-'LavaCrossing\|DoorKey-6x6'}
export EH_CODE=${EH_CODE:-$HOME/effective-horizon}
export JULIA=${JULIA:-julia}
export PYTHONPATH=$EH_CODE
JOBS=${JOBS:-2}

one() {
  d=$1
  cd "$EH_CODE"
  s=$(date +%s)
  if [ ! -f "$d/consolidated_analyzed.json" ]; then
    $JULIA --project=EffectiveHorizon.jl EffectiveHorizon.jl/src/analyze_mdp.jl --mdp "$d/consolidated.npz" --horizon 100 > "$d/analyze.log" 2>&1
  fi
  a=$?
  m=$(date +%s)
  $JULIA --project=EffectiveHorizon.jl EffectiveHorizon.jl/src/compute_gorp_bounds.jl --mdp "$d/consolidated.npz" \
    --use_value_dists --horizon 100 --max_k 1 -o "$d/consolidated_gorp_bounds.json" > "$d/bounds.log" 2>&1
  b=$?  # capture before any other command (an earlier version printed the exit status of `date` here)
  [ -f "$d/consolidated_gorp_bounds.json" ] || b="$b (no output file: failed or killed)"
  echo "$(basename "$d") analyze_exit=$a ($((m - s))s) bounds_exit=$b ($(( $(date +%s) - m ))s)"
}
export -f one

ls -d "$SCALED"/*/ | sed 's:/$::' | grep "$PATTERN" | grep -v '_c0$\|_c1$' | while read -r d; do
  [ -f "$d/consolidated_gorp_bounds.json" ] || echo "$d"
done | xargs -r -P "$JOBS" -I{} bash -c 'one "$@"' _ {}
echo ALL_DONE
