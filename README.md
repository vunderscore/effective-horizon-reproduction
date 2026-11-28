# Reproducing *Bridging RL Theory and Practice with the Effective Horizon*

Group reproducibility study (MLRC style) for the Reinforcement Learning course, UZH, Autumn 2026.
Group: Vishaak Prabakar, Harjot Singh, Arjun Roy, Andrea Fraschetti.

- **Paper:** Cassidy Laidlaw, Stuart Russell, Anca Dragan. *Bridging Reinforcement Learning Theory and Practice with the Effective Horizon.* NeurIPS 2023. [arXiv:2304.09853](https://arxiv.org/abs/2304.09853) (we use v3, 11 Jan 2024).
- **Authors' code:** [cassidylaidlaw/effective-horizon](https://github.com/cassidylaidlaw/effective-horizon), tested at commit `1a83eb7` (2024-06-26). We call it; we don't copy it.
- **Dataset:** [BRIDGE v1.1.1 on Zenodo](https://zenodo.org/records/10966777). Only `data/summary.csv` is in this repo. The full MDP archive is about 18 GB.

*Status (28 Nov 2026): 1,230 training runs done and frozen in the snapshot `claude/snapshot-2026-11-28` (see `notes/snapshot_2026-11-28.md`). Extra set A (600 runs, Claim 3) prepared; set B (Atari) only if time allows.*

## Results in one table

| # | Claim we test | Verdict |
|---|---|---|
| 1 | The paper's Tables 1 and 2 reproduce | **Reproduced.** Recomputed exactly from the paper's Table G.4. Our 240 reruns of the released code match the paper (median ratio 1.00× PPO, 1.03× DQN). The dataset's DQN column is about 8× higher than both, and we could not find out why |
| 2 | "The effective horizon H predicts sample complexity better than earlier bounds" survives other "solved" rules and evaluation choices | **Holds in direction, not significant.** H is the best of the paper's five bounds under all 7 rules (lead over EPW +0.10 to +0.15 Spearman), but every 95% interval includes 0 with 12 tasks. A power check shows that even the paper's own numbers need nearly all 155 tasks to show it |
| 3 | H predicts whether a reward-shaping bonus helps | **Not supported.** For the authors' bonus at five strengths, H predicts the wrong direction for both algorithms on both games. Over five bonus kinds, H gets the direction right in 7 of 20 cases (EPW 5, 1/P 5) |
| 4 | H predicts difficulty on tasks we built ourselves (corridors, the paper's Figure 2 toys) | **Partly supported.** H is right where the paper argues it should be (delayed rewards; frequent small rewards). But its "impossible" verdict for decoy tasks is wrong, it overstates effect sizes, and a simple baseline, 1/P(random episode optimal), ranks the 18 tasks best |

Full write-up: [`report/report_draft.md`](report/report_draft.md) (snapshot of the live report). Overview, glossary and map of notes: [`notes/project_brief.md`](notes/project_brief.md).

## Repository layout

```
setup/        install instructions + the fixes we needed; pinned package versions
data/         small inputs that ship with the repo
  summary.csv, summary_sticky.csv   BRIDGE tables (authors', CC-BY-4.0; the sticky one is NOT used)
  paper_table_G4.csv                the paper's Table G.4, typed in by us
  shaping_potentials/               bonus tables for the Claim 3 shaping kinds
  custom_mdps/                      Claim 4 toy tasks (exact tables) + summary.csv (theory values, optimal returns)
  custom_tables/                    exact tables + authors' Julia outputs for all our own tasks (Claim 4)
analysis/     one script per result; each prints the table that lands in results/
scripts/      training (train_logged.py), batch runner, scorer, our environments, small helpers
results/      script outputs (text tables, scored runs, raw-log archives *.tar.gz)
notes/        one plain-language note per piece of work; progress_log.md is the dated record
report/       report draft and figures (poster to come)
```

## Setup

1. **Authors' code + Python 3.10 + Julia 1.9.4:** follow [`setup/SETUP.md`](setup/SETUP.md). It covers the three fixes we needed (missing `setuptools`, Atari ROMs, Julia packages). Exact versions: `setup/requirements-frozen.txt`.
2. **Analysis only** (no training): `pip install -r setup/requirements-analysis.txt`.
3. **Training on another machine** (we used a Windows laptop with Anaconda): install the authors' package, then `pip install -r setup/requirements-train.txt`. Set `OMP_NUM_THREADS=1` per run; `run_rerun_set.py` does this.
4. **BRIDGE subset** (only for Claims 3 and 4 theory and our own H). Download the BRIDGE archive and copy these 23 MiniGrid folders (about 85 MB) to `~/data/bridge/`:
   - `mdps/`: DoorKey-5x5, DoorKey-6x6, DoorKey-8x8, Empty-5x5, Empty-8x8, Empty-16x16, FourRooms, KeyCorridorS3R1, LavaCrossingS9N1, LavaGapS6, MultiRoom-N2-S4, ObstructedMaze-1Dl, SimpleCrossingS9N1, Unlock (all `MiniGrid-…-v0`).
   - `mdps_with_reward_shaping/`: the 8 DoorKey-6x6/8x8 shaped versions and LavaCrossingS9N1-DistanceShaped.
5. **Our own tasks' tables** (Claim 4): `cp -r data/custom_tables/* ~/data/`. This creates `~/data/custom`, `~/data/figure2` and `~/data/figure2s`.

Run every command below **from the repo root**. Analysis scripts print their result: redirect it to the file named in the table.

## How to reproduce each result

**Cost guide.** Most analysis scripts take seconds to minutes; `zero_compute_checks.py` takes about 4 minutes. Julia bound computations take up to about 1.7 hours per MDP. Training sets take hours to days on a laptop (the 240 reruns took about 19 h with 10 jobs).

### Claim 1: Tables 1 and 2

| Result | Command | Output | Note |
|---|---|---|---|
| Tables 1–2 from the paper's and the dataset's numbers, paper vs dataset | `python analysis/compare_paper_dataset.py` | `results/dataset_comparison/output.txt` | `notes/dataset_comparison.md` |
| Authors' code check (Julia analysis, GORP, PPO/DQN on 3 MDPs) | see [`notes/code_check_step1.md`](notes/code_check_step1.md) | `results/analysis_check/`, `gorp_check/`, `rl_check/` | `notes/code_check_step1.md` |
| 240 reruns (12 MiniGrid × PPO/DQN × 2 settings × 5 seeds) | `python scripts/run_rerun_set.py --jobs 8` then `python scripts/score_runs.py results/reruns > results/reruns/scores.txt` | `results/reruns/` | `notes/reruns_table2.md` |
| Table 2 on our reruns, rules R1–R8 | `python analysis/table2_reruns.py` | `results/table2_reruns/output.txt` | `notes/reruns_table2.md` |

### Claim 2: robustness of "H beats earlier bounds"

| Result | Command | Output | Note |
|---|---|---|---|
| Game-clustered bootstrap, per benchmark, simple baselines, Table 3a | `python analysis/zero_compute_checks.py` | `results/zero_compute_checks/output.txt` | `notes/zero_compute_checks.md` |
| Same comparison under rules R1–R8 on our reruns | `python analysis/table2_reruns.py` | `results/table2_reruns/output.txt` | `notes/reruns_table2.md` |
| Power: how many tasks are needed to see H > EPW | `python analysis/power_claim2.py` | `results/power_claim2/output.txt` | `notes/uncertainty.md` |
| Why 1/P does so well | `python analysis/why_random_baseline.py` | `results/why_random_baseline/output.txt` | `notes/why_findings.md` |

### Claim 3: reward shaping

| Result | Command | Output | Note |
|---|---|---|---|
| Build the shaping-strength MDPs (c = −1 … 2) | `python analysis/build_scaled_shaping.py` | `~/data/scaled/` | `notes/shaping_dose_response.md` |
| Their H, EPW, k_min (authors' Julia) | `EH_CODE=~/effective-horizon JULIA=~/jl/bin/julia analysis/run_scaled_shaping_julia.sh ~/data/scaled` then `python analysis/scaled_shaping_summary.py` | `results/scaled_shaping/output.txt` | same |
| Strength runs (90 DQN + 90 PPO) | `python scripts/run_rerun_set.py --shaping` then `python scripts/score_runs.py results/shaping > results/shaping/scores.txt` | `results/shaping/` | same |
| Strength results | `python analysis/shaping_runs.py` | `results/shaping_runs/output.txt` | same |
| Build the four other bonus kinds; check the trainer's bonus against the tables | `python analysis/build_shaping_kinds.py`; `python analysis/check_shaping_kinds_wrapper.py` | `~/data/kinds/`, `data/shaping_potentials/`, `results/shaping_kinds/wrapper_check.txt` | same |
| Their theory values; why Lava gives H = ∞ | `analysis/run_scaled_shaping_julia.sh ~/data/kinds`; `python analysis/shaping_kinds_theory.py`; `python analysis/shaping_kinds_why.py` | `results/shaping_kinds/theory.txt`, `why.txt` | same |
| Kind runs (160) and results | `python scripts/run_rerun_set.py --kinds`, score as above, `python analysis/shaping_kinds_runs.py` | `results/shaping_kinds/runs.txt` | same |
| Why DQN gets stuck (traces, Double DQN, time-out variants, tabular Q, value gaps) | `dqn_shaping_trace.py`, `dqn_shaping_mechanism.py`, `shaping_dqn_behaviour.py`, `tabular_q_shaping.py`, `shaping_gap_profile.py`, `shaping_optimal_policy_check.py` (all in `analysis/`; usage at the top of each) | `results/shaping_why/` | `notes/why_findings.md` |
| Seed intervals for Claims 3 and 4 | `python analysis/seed_bootstrap.py` | `results/uncertainty/output.txt` | `notes/uncertainty.md` |
| **Set A (after the 28 Nov snapshot):** the authors' shaped versions of our tasks, 30 MDPs, 600 runs | `python scripts/run_rerun_set.py --bridge-shaped --jobs 10`, then `python analysis/table3a_reruns.py` | `results/shaping_bridge/`, `results/table3a_reruns/output.txt` | `notes/table3a_reruns.md` (plan and predictions written before the runs) |

### Claim 4: our own tasks

| Result | Command | Output | Note |
|---|---|---|---|
| Figure 2 toy tables (ours vs authors' code); shuffled-label versions | `python analysis/figure2_synthetic.py`, `analysis/run_figure2_julia.sh`; `python analysis/build_toy_shuffled.py` | `results/figure2_synthetic/output.txt`, `results/custom_envs/toy_shuffled_build.txt` | `notes/own_effective_horizon.md`, `notes/custom_envs.md` |
| Corridor tables match the live games | `python analysis/check_custom_envs.py` | `results/custom_envs/check.txt` | `notes/custom_envs.md` |
| Theory values and predictions (written before training) | `python analysis/custom_theory.py` | `results/custom_envs/theory.txt`, `data/custom_mdps/summary.csv` | same |
| Training runs (540 main + 110 optional) | `python scripts/run_rerun_set.py --custom`; `--extra`; then `python scripts/score_runs.py results/custom > results/custom/scores.txt` | `results/custom/` | same |
| Results; optional tests (bump size, decoy distance) | `python analysis/custom_runs.py`; `python analysis/trap_distance_random.py`; `python analysis/optional_tests.py` | `results/custom_envs/runs.txt`, `trap_distance_random.txt`, `results/optional_tests/output.txt` | same |
| Our own H implementation, vs the authors' bound and GORP runs | `python analysis/own_effective_horizon.py`; `python analysis/own_eh_vs_gorp_runs.py`; `python analysis/own_eh_table2.py` | `results/own_effective_horizon/` | `notes/own_effective_horizon.md` |

### Training tools

- `scripts/train_logged.py`: one run, using the authors' environment wrappers and hyperparameters. It logs every training episode, every iteration and a greedy evaluation every 1,000 steps. It does not stop early.
- `scripts/run_rerun_set.py`: runs a whole set in parallel on any OS. Use `--dry-run` to list the runs and `--jobs N` to set parallelism.
  - It is restartable: stop it with Ctrl+C and start it again, and finished runs are skipped. Runs that crashed are redone.
- `scripts/score_runs.py`: turns logged runs into sample complexities under rules R1–R8. Rules: `notes/claims_and_controls.md`. Aggregation as in the paper: median over 5 seeds, then minimum over the 2 settings.

## Raw data

- **In the repo:** scored runs (`runs_scored.csv`, `aggregated.csv`) and per-run `meta.json` for every training run, plus all analysis outputs.
- **Raw per-episode logs, Claims 1 and 3:** `results/reruns_raw_logs.tar.gz`, `results/shaping_raw_logs.tar.gz`, `results/shaping_kinds_raw_logs.tar.gz`.
- **Raw per-episode logs, Claim 4:** too large for git. They are on the group laptop (`custom-all.tar.gz`, `custom-shuf.tar.gz`, `extra-runs.tar.gz`). *To do: back them up and link them here.*

## Deviations from the authors' setup

| # | Deviation | Why | Expected impact |
|---|---|---|---|
| D1 | Python 3.10 with dependency versions resolved in Oct 2026 (SB3 2.2.1, gymnasium 0.29.1, minigrid 2.2.1) | The repo pins ranges, not versions | Small; reruns match the paper |
| D2 | Atari ROMs copied from the `ale-py` 0.10.1 wheel | AutoROM download blocked in our workspace | None (same files; Atari not used for training) |
| D3 | Added `setuptools<70` | `sacred` needs `pkg_resources`, missing from the repo's requirements | None |
| D4 | Julia 1.9.4 from conda-forge, packages straight from GitHub | Julia servers blocked | None: outputs identical to the authors' |
| D5 | `OMP_NUM_THREADS=1` per training run | Thread fights made runs about 10× slower | Speed only |
| D6 | Code check: 500k / 1M step budget instead of 5M | Compute | Only affects runs that had not converged |
| D7 | Code check on KeyCorridor: 3 seeds, one setting per algorithm | Kept the first check small | Weaker estimate; reported as such |
| D8 | Behaviour-cloning test fails (PyTorch ≥ 2.6 `weights_only`) | Library change | Affects only the exploration-policy claim, which we do not test |
| D9 | Our own logging trainer: no early stopping, greedy evaluation every 1k steps (authors: 10k), all rules scored from one run, stop when all rules have fired + 200k steps, or at 2M steps (paper: 5M) | Needed to compare "solved" rules; compute | None on the released code's rule (R3/R8). The 2M cap changes no aggregated value (checked in `table2_reruns.py`). Claims 3 and 4 sets also stop at 2M |
| D10 | Training on a Windows laptop (Anaconda, `setup/requirements-train.txt`) | Compute | A test run gave identical results to the cloud workspace |
| D11 | Shaping strengths c ≠ 1: reward = base + c × (authors' bonus) | Claim 3 dose-response (our extension) | c = 0 and c = 1 equal the authors' MDPs exactly |
| D12 | Four new bonus kinds (ideal PBRS, straight-line PBRS, noisy PBRS at 4 noise sizes, step penalty), applied during training by a wrapper that looks up a table | Claim 3 extension | Not a paper number. The wrapper is checked against the tables in every reachable state |
| D13 | Our own corridor tasks: authors' MiniGrid wrappers + an outer wrapper for coin/decoy rewards (Floor tiles, since the authors' state code only rebuilds standard objects; outside, because the authors' wrapper turns any positive reward into 1) | Claim 4 (replaced the original Claim 4 on 16 Nov) | Not a paper number. Tables were built with the authors' `construct_mdp.jl` and checked against 2,000 random games per task |
| D14 | Figure 2 toys trained with PPO/DQN on a one-hot state observation; rebuilt with shuffled action labels | The paper only computes their theory. The original toys let a network learn "always press 0" | Theory unchanged (checked); original-toy runs kept as evidence |
| D15 | DQN mechanism variants (Double DQN, time-out as episode end), tabular Q-learning | Claim 3 "why" tests | Diagnostics only |
| D16 | State lookup by a platform-independent key (`scripts/state_keys.py`) | The authors' pickled state differs between Windows and Linux (int32 vs int64) | None after the fix; 118 affected runs were redone |
| D17 | `train_logged.py --device`, default `cpu` (recorded as `device_used` in `meta.json`) | All runs up to 28 Nov used CPU-only torch; pinning keeps the MiniGrid sets on the CPU if CUDA torch is installed for the Atari set | None: SB3's default `auto` was already the CPU |

## Bugs we found and fixed (in our own code)

- **Platform-dependent state hash and truncated keys** broke the shaping-kind bonus lookup on Windows. Fixed by D16; 118 runs redone; exhaustive check added.
- **Toy shortcut:** the correct action was always 0. Fixed by D14; 180 runs redone.
- **Crashed runs were counted as finished** (unsolved). The trainer now records the error, and the runner and scorer skip such runs (`scripts/mark_crashed_runs.py` marks old ones).
- **A Julia batch script reported exit status 0** for a job killed for lack of memory. Fixed; the job was rerun.

## Known open items

- **Rebuilding the corridor tables from scratch.** A test rebuild on 20 Nov with `construct_mdp.jl` found 12 states for corridor S instead of the 36 in our checked tables. The likely cause is how our environments were registered in the Julia/Python bridge at build time; this is not yet confirmed. Until it is fixed, use the checked tables in `data/custom_tables/`. All Claim 4 theory outputs reproduce exactly from them (`custom_theory.py`, `trap_distance_random.py`).
- Back up the Claim 4 raw logs (see Raw data).

## Credits

The BRIDGE dataset and the original code are by Laidlaw, Russell and Dragan (see links above). `data/summary.csv` and `data/summary_sticky.csv` are theirs (CC-BY-4.0). Analysis code and notes were written by the group with help from Claude (Anthropic).
