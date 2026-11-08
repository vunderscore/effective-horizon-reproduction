#!/usr/bin/env bash
# Compute k-QVI, EPW and the effective-horizon bound (k = 1) with the authors' Julia code for
# every scaled-shaping MDP built by analysis/build_scaled_shaping.py.
# Usage: EH_CODE=~/effective-horizon JULIA=~/jl/bin/julia analysis/run_scaled_shaping_julia.sh [~/data/scaled]
set -u
SCALED=${1:-$HOME/data/scaled}
EH_CODE=${EH_CODE:-$HOME/effective-horizon}
JULIA=${JULIA:-julia}
export PYTHONPATH=$EH_CODE
cd "$EH_CODE"
# small MDPs first; skip c=0/c=1 for DoorKey-8x8 (identical to the dataset's own analysis)
for d in $(ls -d "$SCALED"/*LavaCrossing* "$SCALED"/*DoorKey-6x6* "$SCALED"/*DoorKey-8x8*_c0.5 "$SCALED"/*DoorKey-8x8*_c2 "$SCALED"/*DoorKey-8x8*_c-1); do
  [ -f "$d/consolidated_gorp_bounds.json" ] && continue
  s=$(date +%s)
  $JULIA --project=EffectiveHorizon.jl EffectiveHorizon.jl/src/analyze_mdp.jl --mdp "$d/consolidated.npz" --horizon 100 > "$d/analyze.log" 2>&1
  a=$?
  m=$(date +%s)
  $JULIA --project=EffectiveHorizon.jl EffectiveHorizon.jl/src/compute_gorp_bounds.jl --mdp "$d/consolidated.npz" \
    --use_value_dists --horizon 100 --max_k 1 -o "$d/consolidated_gorp_bounds.json" > "$d/bounds.log" 2>&1
  echo "$(basename "$d") analyze_exit=$a ($((m - s))s) bounds_exit=$? ($(( $(date +%s) - m ))s)"
done
echo ALL_DONE
