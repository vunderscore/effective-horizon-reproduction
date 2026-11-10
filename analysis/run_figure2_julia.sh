#!/usr/bin/env bash
# Run the authors' Julia analysis (k_min, EPW, k = 1 effective-horizon bound) on the Figure 2 toy MDPs
# written by analysis/figure2_synthetic.py, so they can be compared with our own implementation.
# Usage: EH_CODE=~/effective-horizon JULIA=~/jl/bin/julia analysis/run_figure2_julia.sh [~/data/figure2]
set -u
DIR=${1:-$HOME/data/figure2}
EH_CODE=${EH_CODE:-$HOME/effective-horizon}
JULIA=${JULIA:-julia}
cd "$EH_CODE"
for d in "$DIR"/fig2_*; do
  [ -f "$d/consolidated_gorp_bounds.json" ] && continue
  T=$(basename "$d" | sed 's/.*_T\([0-9]*\)_.*/\1/')
  $JULIA --project=EffectiveHorizon.jl EffectiveHorizon.jl/src/analyze_mdp.jl --mdp "$d/consolidated.npz" --horizon "$T" > "$d/analyze.log" 2>&1
  $JULIA --project=EffectiveHorizon.jl EffectiveHorizon.jl/src/compute_gorp_bounds.jl --mdp "$d/consolidated.npz" \
    --use_value_dists --horizon "$T" --max_k 1 -o "$d/consolidated_gorp_bounds.json" > "$d/bounds.log" 2>&1
  echo "$(basename "$d") exit=$?"
done
echo ALL_DONE
