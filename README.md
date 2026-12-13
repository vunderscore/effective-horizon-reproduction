# Reproducing *Bridging RL Theory and Practice with the Effective Horizon*

A reproducibility study (MLRC style) for the Reinforcement Learning course at the University of Zurich, Autumn 2026.

**Authors:** Vishaak Prabakar, Harjot Singh, Arjun Roy, Andrea Fraschetti.

- **Paper:** Cassidy Laidlaw, Stuart Russell, Anca Dragan. *Bridging Reinforcement Learning Theory and Practice with the Effective Horizon.* NeurIPS 2023. [arXiv:2304.09853](https://arxiv.org/abs/2304.09853) (v3, 11 Jan 2024).
- **Authors' code:** [cassidylaidlaw/effective-horizon](https://github.com/cassidylaidlaw/effective-horizon), tested at commit `1a83eb7`. We call it; we do not copy it.
- **Data:** [BRIDGE v1.1.1 on Zenodo](https://zenodo.org/records/10966777). Only the summary tables are in this repository; the full MDP archive is about 18 GB.

## Results

The paper claims that one number per task, the **effective horizon H**, predicts how many steps deep RL (PPO, DQN) needs. It also claims H predicts whether a reward-shaping bonus helps. We tested four claims with about 1,830 training runs:

| # | Claim we test | Verdict |
|---|---|---|
| 1 | The paper's Tables 1 and 2 reproduce | **Reproduced.** Our metric code recomputes both tables exactly from the paper's per-task numbers. Our 240 reruns of the released code match the paper (median ratio 1.00× PPO, 1.03× DQN). The published dataset's DQN column is several times higher than both (6.7× the paper's over 98 tasks; 8× our reruns on the 8 tasks both solve), for reasons we could not determine |
| 2 | "H predicts sample complexity better than earlier bounds" survives other definitions of "solved" | **Holds in direction, not significant.** H is the best of the paper's five bounds under all 7 rules (lead over EPW +0.10 to +0.15 Spearman), but every 95% interval includes 0 with 12 tasks. A power analysis shows this is expected even if the paper is right |
| 3 | H predicts the effect of reward shaping | **Partly supported.** On the authors' own bonuses across 14 games (32 pairs, 600 runs), H predicts the direction of the effect more often than EPW or a random-play baseline (PPO 18/32 vs 12 and 11). It does not predict the size or ranking of effects, and it is wrong on bonuses we designed where random play is misleading |
| 4 | H predicts difficulty on tasks we built (corridors, the paper's Figure 2 toys) | **Partly supported.** H is right where the paper argues it should be (delayed rewards; frequent small rewards). But it calls decoy tasks impossible that PPO solves, it overstates effect sizes, and the random-play baseline 1/P ranks the 18 tasks best |

- **Short overview, glossary and guide to the documents:** [`docs/overview.md`](docs/overview.md).
- **Full account, claim by claim:** [`report/interim_report.md`](report/interim_report.md). The final report will be added to `report/`.

## Repository layout

```
README.md           this file: results, setup, how to reproduce every result, deviations
LICENSE             MIT, for our code (the BRIDGE data and the authors' code keep their own licences)
docs/               one plain-language note per part of the study; lab_notebook.md is the dated record
report/             interim report and figures (final report and poster to be added)
analysis/           one script per result; each prints the table that is saved in results/
scripts/            training (train_logged.py), batch runner, scorer, our environments, checks
data/               small inputs that ship with the repository
  summary.csv                 BRIDGE summary table (authors', CC-BY-4.0)
  summary_sticky.csv          from the authors' follow-up paper; not used
  paper_table_G4.csv          the paper's Table G.4, typed in by us
  shaping_potentials/         bonus tables for our Claim 3 bonus kinds
  custom_mdps/, custom_tables/  exact tables and theory values for our own tasks (Claim 4)
results/            script outputs: text tables, scored runs (runs_scored.csv, aggregated.csv), per-run meta.json
setup/              installation instructions and pinned package versions
```

## Setup

1. **Authors' code, Python 3.10 and Julia 1.9.4:** follow [`setup/SETUP.md`](setup/SETUP.md). It includes the three fixes we needed (missing `setuptools`, Atari ROMs, Julia packages). Exact versions: `setup/requirements-frozen.txt`.
2. **Analysis only (no training):** `pip install -r setup/requirements-analysis.txt`. Most tables in `results/` regenerate from the scored runs in this repository alone. The exceptions need theory values of MDPs built from the BRIDGE subset (steps 4–5, then the Julia step in the Claim 3 table): `shaping_runs.py`, `shaping_kinds_runs.py` and the scripts that build or check those MDPs.
3. **Training:** install the authors' package, then `pip install -r setup/requirements-train.txt`. We trained on a Windows laptop (Anaconda) and checked a run against a Linux machine: identical results. The runner sets `OMP_NUM_THREADS=1` per run.
4. **BRIDGE subset** (only for the Claim 3 and 4 theory and our own H). From the BRIDGE archive, copy these 23 MiniGrid folders (about 85 MB) to `~/data/bridge/`:
   - `mdps/`: DoorKey-5x5, DoorKey-6x6, DoorKey-8x8, Empty-5x5, Empty-8x8, Empty-16x16, FourRooms, KeyCorridorS3R1, LavaCrossingS9N1, LavaGapS6, MultiRoom-N2-S4, ObstructedMaze-1Dl, SimpleCrossingS9N1, Unlock (all `MiniGrid-…-v0`);
   - `mdps_with_reward_shaping/`: the 8 DoorKey-6x6/8x8 shaped versions and LavaCrossingS9N1-DistanceShaped.
5. **Tables of our own tasks** (Claim 4): `cp -r data/custom_tables/* ~/data/`.

Run every command below **from the repository root**. Analysis scripts print their result; redirect it to the output file named in the tables (for example `python analysis/table2_reruns.py > results/table2_reruns/output.txt`).

## How to reproduce each result

**Cost guide.** Most analysis scripts take seconds to a few minutes. The authors' Julia bound computation takes up to about 1.7 hours per MDP. Training sets take hours to days on a laptop (the 240 reruns took about 19 hours with 10 parallel jobs; set A several days).

### Claim 1: Tables 1 and 2

| Result | Command | Output | Details |
|---|---|---|---|
| Tables 1–2 from the paper's and the dataset's numbers | `python analysis/compare_paper_dataset.py` | `results/dataset_comparison/output.txt` | [`dataset_comparison.md`](docs/dataset_comparison.md) |
| Check of the authors' code (Julia analysis, GORP, PPO/DQN) | see the note | `results/analysis_check/`, `gorp_check/`, `rl_check/` | [`code_check.md`](docs/code_check.md) |
| 240 reruns (12 MiniGrid tasks × PPO/DQN × 2 settings × 5 seeds) | `python scripts/run_rerun_set.py --jobs 8` | `results/reruns/` | [`claim1_2_reruns.md`](docs/claim1_2_reruns.md) |
| Table 2 on our reruns, rules R1–R8 | `python analysis/table2_reruns.py` | `results/table2_reruns/output.txt` | same |

### Claim 2: robustness of "H beats earlier bounds"

| Result | Command | Output | Details |
|---|---|---|---|
| Game-clustered bootstrap, per benchmark, simple baselines | `python analysis/zero_compute_checks.py` | `results/zero_compute_checks/output.txt` | [`zero_compute_checks.md`](docs/zero_compute_checks.md) |
| The comparison under rules R1–R8 on our reruns | `python analysis/table2_reruns.py` | `results/table2_reruns/output.txt` | [`claim1_2_reruns.md`](docs/claim1_2_reruns.md) |
| Power: how many tasks are needed to see H beat EPW | `python analysis/power_claim2.py` | `results/power_claim2/output.txt` | [`uncertainty.md`](docs/uncertainty.md) |
| Why the random-play baseline does so well | `python analysis/why_random_baseline.py` | `results/why_random_baseline/output.txt` | [`why_findings.md`](docs/why_findings.md) |
| H vs 1/P and EPW per benchmark (paper's and dataset's numbers), game-clustered intervals | `python analysis/benchmark_h_vs_random.py` | `results/zero_compute_checks/benchmark_h_vs_random.txt` | [`poster_check.md`](docs/poster_check.md) |

### Claim 3: reward shaping

| Result | Command | Output | Details |
|---|---|---|---|
| Bonus-strength MDPs (c = −1 … 2) | `python analysis/build_scaled_shaping.py` | `~/data/scaled/` | [`claim3_shaping_strength_and_kinds.md`](docs/claim3_shaping_strength_and_kinds.md) |
| Their H, EPW, k_min (authors' Julia code) | `EH_CODE=~/effective-horizon JULIA=~/jl/bin/julia analysis/run_scaled_shaping_julia.sh ~/data/scaled`, then `python analysis/scaled_shaping_summary.py` | `results/scaled_shaping/output.txt` | same |
| Strength runs (180) and results | `python scripts/run_rerun_set.py --shaping`, then `python analysis/shaping_runs.py` | `results/shaping/`, `results/shaping_runs/output.txt` | same |
| Four other bonus kinds; check of the training-time bonus against the tables | `python analysis/build_shaping_kinds.py`; `python analysis/check_shaping_kinds_wrapper.py` | `~/data/kinds/`, `data/shaping_potentials/`, `results/shaping_kinds/wrapper_check.txt` | same |
| Their theory values; why LavaCrossing gives H = ∞ | `analysis/run_scaled_shaping_julia.sh ~/data/kinds`; `python analysis/shaping_kinds_theory.py`; `python analysis/shaping_kinds_why.py` | `results/shaping_kinds/theory.txt`, `why.txt` | same |
| Bonus-kind runs (160) and results | `python scripts/run_rerun_set.py --kinds`, then `python analysis/shaping_kinds_runs.py` | `results/shaping_kinds/runs.txt` | same |
| The authors' bonuses on 14 games (set A, 600 runs): pre-flight check, runs, analysis | `python scripts/check_set_a.py`; `python scripts/run_rerun_set.py --bridge-shaped --jobs 10`; `python analysis/table3a_reruns.py` | `results/shaping_bridge/`, `results/table3a_reruns/output.txt` | [`claim3_authors_bonuses.md`](docs/claim3_authors_bonuses.md) |
| Set A: is H's lead on direction more than chance? (game-level tests, constant-guess baselines) | `python analysis/claim3_direction_test.py` | `results/table3a_reruns/direction_test.txt` | [`poster_check.md`](docs/poster_check.md) |
| Why DQN gets stuck (traces, Double DQN, time-out variants, tabular Q-learning, value gaps) | `dqn_shaping_trace.py`, `dqn_shaping_mechanism.py`, `shaping_dqn_behaviour.py`, `tabular_q_shaping.py`, `shaping_gap_profile.py`, `shaping_optimal_policy_check.py` (in `analysis/`; usage at the top of each) | `results/shaping_why/` | [`why_findings.md`](docs/why_findings.md) |
| Seed intervals for Claims 3 and 4 | `python analysis/seed_bootstrap.py` | `results/uncertainty/output.txt` | [`uncertainty.md`](docs/uncertainty.md) |

### Claim 4: our own tasks

| Result | Command | Output | Details |
|---|---|---|---|
| Figure 2 toy tables (ours vs the authors' code); shuffled-label versions | `python analysis/figure2_synthetic.py`, `analysis/run_figure2_julia.sh`; `python analysis/build_toy_shuffled.py` | `results/figure2_synthetic/output.txt`, `results/custom_envs/toy_shuffled_build.txt` | [`claim4_custom_tasks.md`](docs/claim4_custom_tasks.md) |
| Corridor tables match the live games | `python analysis/check_custom_envs.py` | `results/custom_envs/check.txt` | same |
| Theory values and predictions (written before training) | `python analysis/custom_theory.py` | `results/custom_envs/theory.txt`, `data/custom_mdps/summary.csv` | same |
| Training runs (540 main + 110 optional) | `python scripts/run_rerun_set.py --custom`; `python scripts/run_rerun_set.py --extra` | `results/custom/` | same |
| Results; optional tests (bump size, decoy distance) | `python analysis/custom_runs.py`; `python analysis/trap_distance_random.py`; `python analysis/optional_tests.py` | `results/custom_envs/runs.txt`, `trap_distance_random.txt`, `results/optional_tests/output.txt` | same |
| Exact chance that random play reaches the goal or the decoy, all corridors | `python analysis/decoy_exact.py` | `results/custom_envs/decoy_exact.txt` | [`poster_check.md`](docs/poster_check.md) |
| Our independent H implementation, vs the authors' bound and GORP runs | `python analysis/own_effective_horizon.py`; `python analysis/own_eh_vs_gorp_runs.py`; `python analysis/own_eh_table2.py` | `results/own_effective_horizon/` | [`own_effective_horizon.md`](docs/own_effective_horizon.md) |

### Training tools

- `scripts/train_logged.py`: one training run with the authors' environment wrappers and hyperparameters. It logs every training episode, every iteration and a greedy evaluation every 1,000 steps, and does not stop at the first success.
- `scripts/run_rerun_set.py`: runs a whole set in parallel on any OS (`--dry-run` lists the runs, `--jobs N` sets parallelism). It is restartable: stop it and start it again, and finished runs are skipped while crashed runs are redone. When a set finishes, it scores it.
- `scripts/score_runs.py`: turns logged runs into sample complexities under rules R1–R8 (defined in [`claims_and_controls.md`](docs/claims_and_controls.md)). Aggregation as in the paper: median over 5 seeds, then the best of 2 settings.

## Raw data

- **In this repository:** for every training run, the scored result (`runs_scored.csv`, `aggregated.csv`) and its settings (`meta.json`), plus all analysis outputs.
- **Raw per-episode logs** (about 240 MB) are attached to the [GitHub release](../../releases) of this repository, one archive per run set:

| Archive | Run set | Extract from |
|---|---|---|
| `reruns_raw_logs.tar.gz` | 240 reruns (Claims 1–2) | `results/` |
| `shaping_strength_raw_logs.tar.gz` | 180 bonus-strength runs (Claim 3) | `results/` |
| `shaping_kinds_raw_logs.tar.gz` | 160 bonus-kind runs (Claim 3) | `results/shaping/` |
| `set_a_authors_bonuses_raw_logs.tar.gz` | 600 runs on the authors' shaped tasks (Claim 3) | repository root |
| `claim4_custom_raw_logs.tar.gz` | 360 corridor and original-toy runs (Claim 4) | `results/` |
| `claim4_toys_shuffled_raw_logs.tar.gz` | 180 shuffled-toy runs (Claim 4) | `results/` |
| `optional_tests_raw_logs.tar.gz` | 110 optional runs (bump size, decoy distance) | `results/` |

Some archives also contain an older copy of the scored files (`runs_scored.csv`, `aggregated.csv`, `scores.txt`). **Extract without overwriting** the files already in the repository, for example `cd results && tar --skip-old-files -xzf ../reruns_raw_logs.tar.gz` (GNU tar; on Windows `tar -xkzf`). Scripts that need raw logs (for example `seed_bootstrap.py`, the DQN "why" scripts and re-scoring with `scripts/score_runs.py`) then find them in place.

## Deviations from the authors' setup

| # | Deviation | Why | Expected impact |
|---|---|---|---|
| D1 | Python 3.10 with dependency versions resolved in Oct 2026 (SB3 2.2.1, gymnasium 0.29.1, minigrid 2.2.1) | The repository pins ranges, not versions | Small; our reruns match the paper |
| D2 | Atari ROMs copied from the `ale-py` 0.10.1 wheel | ROM download blocked in our workspace | None (same files; Atari not used for training) |
| D3 | Added `setuptools<70` | `sacred` needs `pkg_resources` | None |
| D4 | Julia 1.9.4 from conda-forge, packages straight from GitHub | Julia package servers blocked | None: outputs identical to the authors' |
| D5 | `OMP_NUM_THREADS=1` per training run | Thread contention made runs about 10× slower | Speed only |
| D6 | First code check: 500k / 1M step budget instead of 5M | Compute | Only affects runs that had not converged |
| D7 | First code check on KeyCorridor: 3 seeds, one setting per algorithm | Kept the first check small | Weaker estimate; reported as such |
| D8 | Behaviour-cloning test fails (PyTorch ≥ 2.6 `weights_only`) | Library change | Affects only the exploration-policy claim, which we do not test |
| D9 | Our logging trainer: no early stopping, greedy evaluation every 1k steps (authors: 10k), all rules scored from one run, stop when all rules have fired + 200k steps or at 2M steps (paper: 5M) | Needed to compare "solved" rules; compute | None on the released code's rule (R3/R8); the 2M cap changes no aggregated value of the 240 reruns. In Claims 3–4, "not solved" means not within 2M |
| D10 | Training on a Windows laptop | Compute | A test run gave identical results on Linux |
| D11 | Bonus strengths c ≠ 1: reward = base + c × (authors' bonus) | Claim 3 dose-response (our extension) | c = 0 and c = 1 equal the authors' MDPs exactly |
| D12 | Four new bonus kinds (ideal potential-based, straight-line, noisy at 4 noise sizes, step penalty), applied by a wrapper that looks up a table | Claim 3 extension | Not a paper number; checked against the tables in every reachable state |
| D13 | Our own corridor tasks: the authors' MiniGrid wrappers plus an outer wrapper for coin and decoy rewards | Claim 4 | Not a paper number; tables built with the authors' `construct_mdp.jl` and checked against 2,000 random games per task |
| D14 | Figure 2 toys trained with PPO/DQN on a one-hot state; rebuilt with shuffled action labels | The paper only computes their theory; the original toys let a network learn "always press 0" | Theory unchanged (checked); original-toy runs kept as evidence |
| D15 | DQN diagnostic variants (Double DQN, time-out as episode end) and tabular Q-learning | Claim 3 "why" tests | Diagnostics only |
| D16 | State lookup by a platform-independent key (`scripts/state_keys.py`) | Pickled states differ between Windows and Linux (int32 vs int64) | None after the fix; 118 affected runs were redone |
| D17 | `train_logged.py --device`, default `cpu` (recorded in `meta.json`) | Keeps all MiniGrid runs on the CPU | None: all runs used the CPU |

## Bugs we found and fixed in our own code

- **Platform-dependent state hash and truncated keys** broke the bonus lookup on Windows. Fixed by D16; 118 runs redone; an exhaustive check was added.
- **Toy shortcut:** the correct action was always action 0. Fixed by D14; 180 runs redone.
- **Crashed runs were counted as finished** (unsolved). The trainer now records the error, and the runner and scorer skip such runs (`scripts/mark_crashed_runs.py` marks older ones).
- **A Julia batch script reported success** for a job killed for lack of memory. Fixed; the job was rerun.

## Known limitations

- **Only MiniGrid was retrained.** Atari and Procgen need image-based networks and GPUs, which were out of reach for this project.
- **Rebuilding the corridor tables from scratch** with `construct_mdp.jl` gave 12 states instead of the 36 in our checked tables in a later test. The cause is probably how our environments were registered at build time. Use the checked tables in `data/custom_tables/`; all Claim 4 theory outputs reproduce exactly from them.

## Use of AI tools

We used Claude (Anthropic) as an AI assistant during implementation, analysis and writing. The group chose the paper and the claims, made the design decisions (which tests, which tasks, when to change course), ran all training on our own hardware, reviewed and checked all code and results, and wrote the conclusions. Every reported number is produced by a script in this repository.

## Credits and licence

The BRIDGE dataset and the original code are by Laidlaw, Russell and Dragan; `data/summary.csv` and `data/summary_sticky.csv` are theirs (CC-BY-4.0). Our code is released under the MIT licence (see `LICENSE`).
