# Reproducing *Bridging RL Theory and Practice with the Effective Horizon*

Group reproducibility project for the Reinforcement Learning course (UZH, Autumn 2026).

**Paper:** Cassidy Laidlaw, Stuart Russell, Anca Dragan. *Bridging Reinforcement Learning Theory and Practice with the Effective Horizon.* NeurIPS 2023. [arXiv:2304.09853](https://arxiv.org/abs/2304.09853)
**Authors' code:** [cassidylaidlaw/effective-horizon](https://github.com/cassidylaidlaw/effective-horizon), tested at commit `1a83eb7` (2024-06-26)
**Dataset:** [BRIDGE v1.1.1 on Zenodo](https://zenodo.org/records/10966777). It is not stored in this repo; the MDP archive is about 18 GB.

## Status

| Stage | Status |
|---|---|
| Setup and code check (step 1) | Done. See [`notes/code_check_step1.md`](notes/code_check_step1.md) |
| Paper vs. dataset comparison | Done. See [`notes/dataset_comparison.md`](notes/dataset_comparison.md) |
| Claims and control variables (step 2) | Done. See [`notes/claims_and_controls.md`](notes/claims_and_controls.md) |
| Zero-compute checks (Table 2 robustness, Table 3a) | Done. See [`notes/zero_compute_checks.md`](notes/zero_compute_checks.md) |
| Proposal | Done (shared as a Claude Doc with the TA) |
| Reruns with full logging (Claims 1, 2a) | Running on a group laptop (240 runs, started 8 Nov) |
| Shaping dose-response, theory side (Claim 3) | Done for DoorKey-6x6 and LavaCrossingS9N1. See [`notes/shaping_dose_response.md`](notes/shaping_dose_response.md) |
| Shaping dose-response, training runs (Claim 3) | Ready (`run_rerun_set.py --shaping`), not started |

**Code-check headline results:**

- The MDP analysis scripts reproduce the authors' saved outputs **exactly** on 3 MDPs.
- GORP on Freeway-10 needs 8,700 steps, within its effective-horizon bound of 11,100.
- PPO/DQN on MiniGrid KeyCorridorS3R1 reproduce within about 1.4× of the paper.
- On the easiest MDP (Empty-5x5), the released code's success-detection rule creates a floor of about 100 episodes (about 5,300 steps, against the paper's 1,020 and 232).

**Paper vs. dataset headline results:**

- Our code reproduces the paper's Table 1 and Table 2 exactly from the paper's own numbers.
- The dataset's DQN numbers are about 6.7× higher than the paper's. On the dataset's numbers, the effective horizon still clearly beats prior bounds for PPO, but not for DQN.

**Zero-compute check headline results:**

- "Effective horizon beats EPW" survives a bootstrap over whole games and dropping MDPs a random policy already solves, for PPO on both sources and DQN on the paper's numbers; it still fails for DQN on the dataset's numbers.
- A simple baseline, 1 / P(random episode is optimal), comes close to the effective horizon (Spearman 0.69 vs 0.81, paper PPO).
- Table 3a (reward shaping) from the dataset: holds for PPO (Spearman 0.60), not for DQN (0.20; EPW 0.48).

## Repository layout

```
setup/      how to install the authors' code, plus the fixes we needed; frozen package versions
data/       small published tables: BRIDGE summary.csv / summary_sticky.csv (CC-BY-4.0, authors'),
            paper_table_G4.csv (Table G.4 of the paper, transcribed by us)
analysis/   analysis of published numbers (recomputes the paper's Tables 1 and 2)
scripts/    scripts that run the authors' code and check its outputs (see below)
results/    outputs of our runs
  analysis_check/   recomputed analyze_mdp / compute_gorp_bounds outputs + logs
  gorp_check/       run_gorp.jl output for Freeway-10
  rl_check/         PPO/DQN training logs + summary.txt per environment
notes/      code-check note, dataset comparison, claims and control variables, zero-compute checks
report/     proposal, report and poster
```

## Scripts

| Script | What it does |
|---|---|
| `scripts/compare.py` | Compares our recomputed analysis JSONs with the authors' saved ones, field by field |
| `scripts/optimal_return.py` | Exact optimal and random-policy return of a tabular MDP (backward induction) |
| `scripts/run_rl_check.sh` | Runs the paper's PPO/DQN protocol (5 seeds × 2 hyperparameter settings) on one environment |
| `scripts/summarize_rl.py` | Turns training logs into sample complexities (median over seeds, min over settings) |
| `scripts/train_logged.py` | Logging trainer: authors' env and hyperparameters, no early stopping, greedy eval every 1k steps |
| `scripts/score_runs.py` | Scores logged runs under success rules R1–R4 (+R5 flag) |
| `scripts/run_rerun_set.py` | Runs the full rerun set in parallel on any OS; restartable. `python scripts/run_rerun_set.py --jobs 8`; `--shaping --algos DQN` runs the Claim 3 set (90 runs) |
| `analysis/compare_paper_dataset.py` | Paper vs. dataset comparison; recomputes Tables 1 and 2 with bootstrap CIs. Run: `python analysis/compare_paper_dataset.py` |
| `analysis/build_scaled_shaping.py` | Builds shaping strength c MDPs (base + c × shaping) from the dataset subset |
| `analysis/run_scaled_shaping_julia.sh` | Runs the authors' Julia analysis (k_min, EPW, H) on them |
| `analysis/scaled_shaping_summary.py` | Table of H, optimal return etc. per c: `results/scaled_shaping/output.txt` |
| `analysis/own_effective_horizon.py` | Claim 4: our own k_min, EPW, Theorem 5.4 and exact H_1 (needs `setup/requirements-analysis.txt`) |
| `analysis/own_eh_vs_gorp_runs.py`, `analysis/own_eh_table2.py` | Exact GORP success vs the authors' GORP runs; exact H vs bound as predictor |
| `analysis/figure2_synthetic.py`, `analysis/run_figure2_julia.sh` | Figure 2 toy MDPs, ours vs authors' code |
| `analysis/zero_compute_checks.py` | Table 2 vs simple features, game-clustered bootstrap, per benchmark; Table 3a from the dataset (~4 min). Run: `python analysis/zero_compute_checks.py > results/zero_compute_checks/output.txt` |

The Julia scripts (`analyze_mdp.jl`, `compute_gorp_bounds.jl`, `run_gorp.jl`, …) are part of the **authors'** repo, in `EffectiveHorizon.jl/src/`. We call them; we don't copy them.

### Reproducing the code check

After following [`setup/SETUP.md`](setup/SETUP.md), run from the root of this repo:

```bash
# 1. MDP analysis (example: Freeway-10, horizon 10)
cd ~/effective-horizon && export PYTHONPATH=$(pwd)
OUT=$OLDPWD/results/analysis_check/freeway_10_fs30; mkdir -p $OUT
cp data/mdps/freeway_10_fs30/consolidated.npz $OUT/
julia --project=EffectiveHorizon.jl EffectiveHorizon.jl/src/analyze_mdp.jl --mdp $OUT/consolidated.npz --horizon 10
julia --project=EffectiveHorizon.jl EffectiveHorizon.jl/src/compute_gorp_bounds.jl --mdp $OUT/consolidated.npz \
      --use_value_dists --horizon 10 --max_k 2 -o $OUT/consolidated_gorp_bounds.json
cd - && python scripts/compare.py freeway_10_fs30

# 2. GORP (k = 1)
python scripts/optimal_return.py ~/effective-horizon/data/mdps/freeway_10_fs30/consolidated.npz 10
julia --project=~/effective-horizon/EffectiveHorizon.jl ~/effective-horizon/EffectiveHorizon.jl/src/run_gorp.jl \
      --mdp ~/effective-horizon/data/mdps/freeway_10_fs30/consolidated.npz --horizon 10 \
      --max_sample_complexity 100000000 --num_runs 101 --optimal_return 1 --k 1 -o results/gorp_check/freeway_k1.json

# 3. PPO/DQN
scripts/run_rl_check.sh BRIDGE/MiniGrid-Empty-5x5-v0 500000
python scripts/summarize_rl.py results/rl_check/BRIDGE_MiniGrid-Empty-5x5-v0
```

Horizons for the other bundled MDPs: `maze_easy_l0_30_fs1` uses 30, `MiniGrid-KeyCorridorS3R1-v0` uses 100.

## Deviations from the original setup

All deviations are listed, with reasons, in the deviations log in [`notes/code_check_step1.md`](notes/code_check_step1.md).
