# CLAUDE.md

Context for Claude (and new teammates) working in this repo.

## What this project is

Group reproducibility project (MLRC style) for the UZH Reinforcement Learning course, Autumn 2026. Group: Vishaak Prabakar, Harjot Singh, Arjun Roy, Andrea Fraschetti. Poster session: 15 Dec 2026.

We test claims of Laidlaw, Russell, Dragan, *Bridging RL Theory and Practice with the Effective Horizon* (NeurIPS 2023; we use arXiv v3, 11 Jan 2024). Authors' code: `cassidylaidlaw/effective-horizon` (tested at commit `1a83eb7`), not vendored here. Data: BRIDGE on Zenodo (v1.1.1); only `data/summary.csv` is in this repo, the 18 GB MDP archive is not.

Paper in one paragraph: BRIDGE = 155 deterministic MDPs (67 Atari, 55 Procgen, 33 MiniGrid) with full tabular representations. GORP tries all k-step action sequences, scores each with m random rollouts, and acts greedily. Effective horizon H = min_k (k + log_A m_k); GORP needs T²A^H steps. The paper claims T²A^H predicts PPO/DQN sample complexity better than worst-case, covering-length, EPW and UCB bounds (Table 2), and predicts reward-shaping effects (Table 3a).

## The four claims we test (priority order; drop 4 first)

1. Tables 1 and 2 reproduce (paper numbers, dataset, our reruns).
2. "H beats prior bounds" survives other success-detection rules (2a, needs reruns) and other evaluation choices (2b, done).
3. H predicts the effect of reward shaping (reanalysis done; dose-response runs to do).
4. (Changed 16 Nov) H predicts difficulty on our own tasks built so that H, EPW and 1/P disagree: 9 corridor tasks (Sparse/Coins/Trap × 3 sizes, `scripts/custom_envs.py`) + the 9 Figure 2 toy tasks, trained with PPO/DQN (360 runs). The independent H implementation (done) is the check on H's values.

Details, success rules R1–R5, rerun MDP list and control variables: `notes/claims_and_controls.md`.

## Key findings so far (don't rediscover these)

- Authors' Julia analysis reproduces their saved outputs exactly; our Table 1/2 code reproduces the paper's tables exactly from Table G.4.
- **Three sources of PPO/DQN numbers disagree** (paper G.4, dataset, our rerun of the released code). Dataset DQN is ~6.7× higher than the paper. Our reruns match the paper, and none of our four success rules reproduces the dataset's DQN numbers (all give ~0.1× the dataset), so the dataset's DQN cause is still unknown.
- Released code (`sb3/train.py`, `LogMedianRewardCallback`) stops when the median of the last 100 *training* episodes is optimal, checked only after 100 episodes; greedy eval every 10k steps. On easy MDPs this measures "steps to collect 100 episodes". Appendix F describes a different rule.
- On dataset numbers, H beats EPW for PPO but not DQN (Spearman diff CI [−0.09, 0.12]). Robust to game-clustered bootstrap and to dropping random-solvable MDPs (`notes/zero_compute_checks.md`).
- 1/P(random episode optimal) is a strong simple baseline (Spearman 0.69 vs EH 0.81, paper PPO).
- Table 3a from the dataset: PPO EH Spearman 0.60 (holds); DQN 0.20 (EPW 0.48 better). "No change" has the lowest median ratio for both.
- Paper Tables G.3 and G.4 disagree on the H bound for 16 MDPs; we use the dataset value (= G.3).
- 240 reruns (`notes/reruns_table2.md`): with the released code's rule (R3), our numbers match paper G.4 on median (1.00× PPO, 1.03× DQN). The dataset's DQN is ~8× higher than ours, so the dataset is the odd source out. EH is the best of the paper's 5 bounds under all rules R1–R4 (lead over EPW +0.10–0.15, CIs include 0 with 12 MDPs). 1/P(random optimal) ties with EH.
- Shaping strength (`notes/shaping_dose_response.md`): H goes to ∞ for DoorKey-6x6 at c = −1 and for LavaCrossingS9N1 at c = 2; middle strengths differ by under 1 unit of H. Lava c = −1 changes the optimal behaviour, so it is excluded. The H bound takes ~1.7 h per DoorKey-6x6 version, so DoorKey-8x8 is postponed.
- DQN shaping runs (90): H does not predict DQN's response. DoorKey-6x6 is solved at c = 0 (240k) but fails at every c > 0 (stuck collecting one bonus). On LavaCrossing, shaping helps DQN, opposite to H; the c = 2 'H = ∞' version is solved in 1.45M. EPW points in DQN's direction.
- DQN stuck on shaped DoorKey: not fixed by time-out-as-ending or Double DQN (0/30 goal each). Over-estimation drops but Q stays flat, and the agent settles on pickup/drop (worth 0.198). Tabular Q is not stuck (`notes/why_findings.md`).
- Shaping kinds (H via Julia): on DoorKey the ideal PBRS bonus gives H 3.79 (EPW 1); straight-line/noisy give ∞; step penalty 7.06. On Lava every kind gives ∞, because with terminal Φ = 0 a lava death scores above a time-out under random play (`results/shaping_kinds/why.txt`). Kinds runs (160, done 15 Nov, `results/shaping_kinds/runs.txt`): H gets the direction right in 7/20 cases (EPW 5, 1/P 5; strict 8/7/9). Right on DoorKey where finite (ideal PBRS speeds PPO 1.7×, step penalty slows both); H = ∞ wrong for PPO 5/6, and PPO solves all 4 'impossible' Lava kinds. DQN is stuck only with bumpy bonuses (authors', noisy), not the smooth ones.
- Claim 4 runs (540, done 19 Nov, `notes/custom_envs.md`): Coins help on larger corridors (H right, 1/P wrong); H = ∞ for Trap wrong for PPO on S/M; delayed vs dense PPO 1.2–1.8× (H 1×, EPW up to 10¹¹×); H overstates effect sizes. Over the 18 main tasks (corridors + shuffled toys), 1/P ranks best (PPO 0.92, DQN 0.80), H worst (0.16, −0.05). Original toys had a shortcut (correct action always 0); use fig2shuf_*. DQN R3 on toys = ε-schedule floor.
- Uncertainty (`notes/uncertainty.md`): seed bootstrap (2,000 resamples) for Claims 3/4. Not solid: authors' bonus slows PPO on DoorKey (1.74× [0.80, 4.67]); bonuses speed PPO on Lava (0.60× [0.24, 1.29]). Claim 4: 1/P − H rank corr +0.76 [+0.59, +0.93]. Claim 2 power: on paper numbers, 96 random tasks show H > EPW significantly < 50% of the time; MiniGrid (33) never.
- Optional tests (done 20 Nov, `analysis/optional_tests.py`): bumps sweep, DQN unaffected at sd 0.01, 1.4× slower at 0.03, failing from 0.05 (threshold ~1.5–2.5× the per-step signal); H = ∞ for all, EPW 1/8/12 follows. Trap distance: DQN ~4× slower even at distance 8 (prediction 'fades with distance' wrong); PPO never slower; H wrong everywhere.
- Set A (5 Dec, 600 runs, `notes/table3a_reruns.md`): authors' bonuses on 14 games. H best on direction (PPO 18/32, DQN 15/32; EPW 12/7, 1/P 11/5); Spearman not significant (PPO 0.37 [−0.16, 0.77], dataset 0.55); 'no change' closest in size. DQN stuck on every Pickup bonus (11/12), never on OpenDoors/Distance. PPO fails 4/6 Distance-on-key/door games (H 13–27). Suggested Claim 3 verdict: partly supported.
- Own H (old Claim 4, `notes/own_effective_horizon.md`): k_min/EPW match the authors 23/23 + 24/24 toy MDPs. Exact H_1 (0/1 returns) is 0.6–2.0 below the authors' bound on all 14 base MDPs. It matches the authors' GORP runs (12/14) only with lowest-index tie-breaking, which the paper never specifies. Exact H predicts GORP (rho 1.00) but not PPO/DQN better than the bound. Figure 2: sparse H≈T, dense/delayed H=1, delayed EPW=T.

## Working conventions

- Run analysis scripts from the repo root: `python analysis/<script>.py > results/<name>/output.txt`. Every number in `notes/` must be regenerable by a script in `analysis/` or `scripts/`.
- Use `analysis/load.py` (merges dataset with `data/paper_table_G4.csv`) and `analysis/table2.py` (`bounds`, `metrics`) rather than re-implementing metrics.
- Sample complexity: `inf` = unsolved within 5M. Spearman over solved MDPs only; AUROC/accuracy predict "solved".
- Bootstraps: 2,000 resamples, `np.random.default_rng(0)`; prefer resampling whole games (cluster key in `analysis/zero_compute_checks.py`).
- Training runs: `OMP_NUM_THREADS=1` per run (2-core machines get ~10× slower otherwise); MiniGrid runs take 3–7 min per ~250k steps on CPU.
- Record every change from the authors' setup in the deviations table in `README.md` with reason and expected impact.
- `data/summary_sticky.csv` belongs to the follow-up (sticky-action) paper; don't mix it in.
- Write notes in plain, short language; lead with the result. Notes go in `notes/`, raw outputs in `results/`, proposal/report/poster in `report/`.

## Status / next steps

Full dated record: `notes/progress_log.md` (append an entry for every step).

Done: setup and code check, paper-vs-dataset comparison, claims and control variables, zero-compute checks, proposal (Claude Doc), logging trainer (`scripts/train_logged.py`) + scorer (`scripts/score_runs.py`) + batch runner (`scripts/run_rerun_set.py`), DoorKey-8x8 pilot (`notes/pilot_doorkey8x8.md`: 60–100 CPU-h for the 240 reruns).

Dataset subset (23 MiniGrid MDP folders: 14 base, 9 shaped) is outside the repo (85 MB of .npz). Shaped and base MDPs have identical states and dynamics up to state order (match by `states` bytes), so any shaping strength c = base + c × shaping can be built exactly.

Done also: 240 reruns, scored (`results/reruns/`, `analysis/table2_reruns.py`).

Done also: 90 DQN shaping runs (`results/shaping/`, `analysis/shaping_runs.py`).

Done also: own H implementation + Figure 2 toy MDPs (Claim 4).

Done also: 90 PPO shaping runs, 160 shaping-kind runs, DQN mechanism tests (Claim 3).

Done also: new Claim 4 tasks built, checked, theory and predictions written (`notes/custom_envs.md`).

Done also: 540 Claim 4 runs, analysed (`analysis/custom_runs.py`). Experiments frozen 22 Nov.

Done also (20 Nov): start-here brief (`notes/project_brief.md`), report snapshot (`report/report_draft.md`), README as reproducibility guide, own-task tables in `data/custom_tables/`.

Handover from the TA-follow-up conversation: `notes/handover_2026-11-28.md`. Snapshot (28 Nov): branch `claude/snapshot-2026-11-28` + `notes/snapshot_2026-11-28.md/.sha256` = frozen fallback; never write into its result folders. Set A (authors' shaped versions, 600 runs) → `results/shaping_bridge/`, analysis `analysis/table3a_reruns.py`, plan `notes/table3a_reruns.md`. Set B (Atari on GPU) only after a timing pilot.

Next: script the corridor-table build (test rebuild gave 12 states, not 36; see README open items), raw-data backup, TA check-in, final report, poster (timeline in `notes/progress_log.md`, 19 Nov).
