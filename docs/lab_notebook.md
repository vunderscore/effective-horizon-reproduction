# Progress log

A dated record of what we did, what we found, and why. Newest entries at the bottom. Each entry links to the note with the details.

## 31 Oct – 1 Nov 2026: setup and code check (step 1)

- **What:** installed the authors' code (Python 3.10, Stable-Baselines3, Julia 1.9.4) in a cloud workspace and ran their test suite.
- **Fixes needed:** a missing package (`setuptools`), Atari ROMs, and Julia installed from conda-forge. None of these are bugs in the authors' maths.
- **Analysis check:** recomputed the effective horizon and the other bounds for 3 bundled MDPs (Freeway, Maze, KeyCorridor). **Exact match** with the authors' saved files.
- **GORP check:** Freeway-10 solved in 8,700 steps, below its bound of 11,100.
- **PPO/DQN check:**
  - Empty-5x5: about 5,300 steps vs the paper's 1,020 / 232. Cause: the released code only declares success after 100 training episodes.
  - KeyCorridor: 236k / 128k vs the paper's 331k / 172k, so the same order of magnitude.
- **Repo:** created `vunderscore/effective-horizon-reproduction`; work happened on a development branch, merged into `main` at the end.
- Details: `docs/code_check.md`.

## 2 Nov 2026: paper vs dataset

- **What:** typed the paper's Table G.4 (all 155 MDPs) into `data/paper_table_G4.csv` and compared it with the dataset's `summary.csv`.
- **Our metric code reproduces Tables 1 and 2 exactly** from the paper's own numbers, which validates our analysis.
- **Theory side consistent:** GORP and the analysis are identical in paper and dataset.
- **Deep RL side not:** the dataset's DQN numbers are about 6.7× higher, and 19 MDPs flip to unsolved.
- **On the dataset's numbers,** H still beats the older bounds for PPO, but not for DQN.
- **Corrected** an earlier mistake: our PDF is arXiv v3 (the final NeurIPS version), not the submission version.
- Details: `docs/dataset_comparison.md`.

## 2 Nov 2026: claims, control variables, zero-compute checks

- **Chose 4 claims** (priority order) and listed every control variable: `docs/claims_and_controls.md`.
- **Zero-compute stress tests:**
  - "H beats EPW" survives resampling by game and dropping MDPs a random policy already solves, except DQN on the dataset's numbers.
  - "1 / P(random episode optimal)" is a strong simple baseline the paper never reports.
  - Table 3a (reward shaping) holds for PPO but not DQN.
  - Details: `docs/zero_compute_checks.md`.
- **Proposal drafted**; RenkuLab compute requested.

## 8 Nov 2026: logging trainer and pilot

- **Built** `scripts/train_logged.py`: the authors' environments and settings, but it logs every episode, checks the greedy policy every 1,000 steps, and doesn't stop at the first success. `scripts/score_runs.py` then scores each run under all success rules (R1–R5).
- **Validated:** our R3 score on Empty-5x5 matches the authors' code (5,632 vs 5,640 steps).
- **Smoke test (Empty-5x5):** PPO is "solved" at 2k–6k steps by the training-episode rules, but its greedy policy never succeeds in 60k steps. The rules disagree hugely on easy MDPs.
- **Pilot (DoorKey-8x8, 1 seed):**
  - PPO never solves it within 2M steps.
  - DQN solves it at about 375k (paper 723k; dataset says unsolved), and all rules agree within 10% there.
  - Estimated compute for all 240 reruns: 60–100 CPU-hours (at most 150).
  - Details: `docs/pilot_doorkey8x8.md`.
- **Added** `scripts/run_rerun_set.py`: runs all 240 reruns in parallel on any OS (Windows, Linux, RenkuLab); restartable.

## 8 Nov 2026: dataset subset received; Claim 3 unblocked

- **Received** 23 MDP folders from the BRIDGE archive: 14 base MiniGrid MDPs and 9 reward-shaped versions. They're kept outside the repo (85 MB of `.npz` files).
- **Checked:** shaped and unshaped versions contain exactly the same states with the same dynamics, just numbered differently. Matching them by stored game state gives the shaping reward as a separate table (values ±0.1, ±0.2). So **any shaping strength c can be built exactly** as base reward + c × shaping, and analysed with the authors' Julia code.
- **Found:** the released shaping has no "potential reset" at the end of an episode, so the misleading strength (c = −1) can change which policy is optimal. Its true optimal return must be computed before training on it.

## 8 Nov 2026: 240 reruns started; first shaping H values

- **Reruns started** on Vishaak's laptop (`run_rerun_set.py --jobs 10`, 14:20 UTC). After 1.5 h: 32 of 240 runs done (easy MDPs first), no errors.
- **Authors' Julia code on our rebuilt shaping MDPs (DoorKey-6x6, door/key shaping):**
  - c = 0 gives exactly the dataset's base values (k_min 1, EPW 14, H = 4.98). This confirms the rebuild is exact.
  - c = 1 is the dataset's own shaped MDP (H = 4.64), so we take it from `summary.csv` instead of recomputing.
  - c = −1 (misleading shaping): k_min jumps from 1 to 16 and the k = 1 H bound becomes infinite. Theory says this version should be much harder.
  - c = 0.5 and c = 2: still running.
- **Compute note:** the H bound is slow (a 16-step search, about 6 min per step on DoorKey-6x6, roughly 1.7 h per MDP). DoorKey-8x8 has 7× more states, so we postponed it; LavaCrossing is tiny and quick.

## 8 Nov 2026: shaping dose-response, theory side done (Claim 3)

- **Julia analysis finished** for DoorKey-6x6 (door/key shaping) and LavaCrossingS9N1 (distance shaping) at c ∈ {−1, 0.5, 2}. c = 0 and 1 come from the dataset.
- **Two strong predictions:** reversed door/key shaping (c = −1) makes DoorKey-6x6 far harder (H goes from 5 to ∞). Doubled distance shaping (c = 2) makes LavaCrossing far harder (H goes from 4.6 to ∞). Middle strengths differ by under 1 unit of H.
- **Caveat:** on LavaCrossing, c = −1 changes which behaviour is optimal (return 0.1, without reaching the goal), so it is left out of the training set.
- **Built:** `train_logged.py --shaping-scale c` (it rescales the authors' shaping reward without touching their code; checked: exact match with base and shaped envs) and `run_rerun_set.py --shaping` (90 DQN runs).
- Details: `docs/claim3_shaping_strength_and_kinds.md`.

## 9 Nov 2026: 240 reruns done and scored; Table 2 under four success rules (Claims 1, 2a)

- **All 240 runs finished** on the laptop (about 19 h, no errors). Results copied to `results/reruns/`.
- **Claim 1:** with the released code's rule, our numbers match the paper's Table G.4 on median (1.00× PPO, 1.03× DQN). The dataset's DQN numbers are about 8× higher than ours, and we solved all 4 MDPs it lists as unsolved for DQN. None of our four rules reproduces the dataset's DQN numbers.
- **Claim 2a:** the effective-horizon bound is the best of the paper's five bounds under all four rules, for PPO and DQN. Its lead over EPW is +0.10 to +0.15 Spearman, but with 12 MDPs the CIs include 0. The simple 1/P(random optimal) baseline is just as good.
- The dataset-only result "H does not beat EPW for DQN" does not reappear in our runs.
- **Started:** 90 DQN shaping runs on the laptop (Claim 3).
- Details: `docs/claim1_2_reruns.md`. Deviations D9–D11 added to `docs/code_check.md`.

## 10 Nov 2026: shaping dose-response, DQN runs done (Claim 3)

- **90 DQN runs finished** on the laptop, no errors. Results in `results/shaping/`, table in `results/shaping_runs/output.txt`.
- **Result:** the effective horizon does not predict DQN's response to shaping strength.
  - DoorKey-6x6: DQN solves the unshaped game (240k) but fails at every positive strength. It keeps collecting one bonus and never reaches the goal. H says these should be as easy or easier.
  - LavaCrossing: shaping helps DQN (not solved by 2M without it; 0.9–1.2M with it). H says shaping makes it steadily harder, and c = 2 "impossible", but DQN solves c = 2 in 1.45M. EPW points in DQN's direction.
- This matches the dataset-only Table 3a check (for DQN, EPW beats EH).
- **Next:** the same set with PPO (the laptop is free).

## 10 Nov 2026: Claim 4, our own effective horizon (done)

- **Built** an independent implementation from the paper's definitions (`analysis/own_effective_horizon.py`). It needs `numba` (added to `setup/requirements-analysis.txt`).
- **k_min and EPW** match the authors' code exactly: 23/23 MiniGrid MDPs and 24/24 toy MDPs.
- **Exact H_1** (possible because base MiniGrid returns are 0 or 1): on all 14 base MDPs it is below the authors' value, by 0.6–2.0. So their numbers are safe but loose upper bounds, needing 2–13× more rollouts than necessary.
- **Check against the authors' real GORP runs:** our computed success probability matches the observed success rate in 12/14 MDPs (mean difference 0.04). This holds only once we copy their tie-breaking (lowest action index wins), which the paper does not mention. The tie rule changes H_1 in 9/14 MDPs.
- **Exact H vs the bound:** exact H predicts GORP almost perfectly (Spearman 1.00, within 1.2×), but PPO/DQN no better than the bound.
- **Figure 2 toy MDPs:** as the paper says. Sparse: H ≈ T. Dense and delayed: H = 1. Delayed: EPW = T.
- Details: `docs/own_effective_horizon.md`.

## 12 Nov 2026: new roadmap; research review; first "why" checks

- **New roadmap** after the TA meeting (agreed with Vishaak):
  1. PPO shaping runs.
  2. Research review.
  3. Explain the shaping results.
  4. New shaping kinds.
  5. Explain Claims 1, 2 and 4.
  6. Structured report.
  Focus: the *why* behind every choice and result.
- **PPO shaping runs started** on the laptop (90 runs).
- **Research review** (`docs/lab_notebook.md`): how published reproducibility reports are built, a gap check per claim, and new tests. Main gap: we report *whether* results hold, rarely *why*.
- **New lead on the dataset's DQN numbers:** dataset v1.1 rebuilt the MiniGrid MDPs and added the follow-up paper's results. The follow-up uses a different "solved" rule, and the repo has two trainers (RLlib and SB3).
- **New rules R6–R8** (no new runs):
  - The paper's text rule (R6) gives 0.7–0.9× the paper's numbers.
  - The full released-code rule (R8) gives 1.00×. So the paper's tables come from the code's rule, not the text's.
  - Greedy evaluation every 10k steps (R7) does not explain the dataset either (DQN 0.18×).
- **Shaping "why" check:** solved the shaped MDPs exactly with γ = 1 and γ = 0.99. The optimal policy always reaches the goal (`analysis/shaping_optimal_policy_check.py`). So DQN getting stuck on a bonus is a learning problem, not a changed task.

## 13 Nov 2026: PPO shaping runs done; DQN "why" traces

- **90 PPO shaping runs finished** (laptop, no errors), scored with all rules (`results/shaping/`, `analysis/shaping_runs.py`).
- **Result:** H also misses PPO's response.
  - DoorKey: PPO gets 1.7–2.2× *slower* with bonuses (H says faster).
  - LavaCrossing: PPO gets 1.5–1.8× *faster* with bonuses (H says slower, and c = 2 impossible; solved in 89k).
  - Reversed DoorKey bonus is unsolved, as H predicts.
  - The dataset's "shaping makes PPO 6× faster on DoorKey" does not reproduce.
- **DQN trace (Q-values):** with shaping, DQN's value estimates become inflated (about 3× the real return) and nearly equal for all actions. It then repeats a do-nothing bonus action ("pickup"/"toggle") on the spot.
  - Without shaping, its values are accurate.
  - Tabular Q-learning (no network) is not affected; shaping speeds it up about 6×.
  - Details: `docs/why_findings.md`.

## 13 Nov 2026: shaping kinds built; report draft started

- **Four new shaping kinds** on DoorKey-6x6 and LavaCrossingS9N1 (`analysis/build_shaping_kinds.py`):
  - potential-based with the true distance;
  - potential-based with straight-line distance;
  - noisy true distance;
  - a −0.01 step penalty.
  - The potential-based ones use F = Φ(s′) − Φ(s) with Φ = 0 at the episode end, so the optimal policy is unchanged. A γ = 0.99 version would have rewarded dawdling under the undiscounted objective H uses, so we did not use it.
  - The training wrapper (`train_logged.py --shaping-kind`) looks up Φ by the exact environment state. Checked: rewards match the tabular MDPs to about 1e-8.
- **Laptop:** 160 runs started (`run_rerun_set.py --kinds`).
- **Cloud:** H for the 8 new MDPs is being computed with the authors' Julia code.
- **Report draft** ("Effective Horizon Reproduction: Report Draft"): every claim, with claim, why chosen, how to test, what we did and why, results, conclusion and why, next steps. Also a discrepancies table and limits. Claim 3 will be updated when the new runs are in.
- **DQN mechanism test script** ready (`analysis/dqn_shaping_mechanism.py`: time-outs as episode ends, Double DQN). It runs after the Julia jobs.

## 13 Nov 2026: shaping-kinds theory done; DQN fixes tested

- **H for the 8 new shaping kinds** (authors' Julia code; `results/shaping_kinds/theory.txt`; `docs/claim3_shaping_strength_and_kinds.md`):
  - DoorKey: the ideal potential-based bonus lowers H from 4.98 to 3.79 (EPW 1). Straight-line and noisy potentials give ∞, the step penalty 7.06.
  - LavaCrossing: every new kind gives H = ∞. Under random play, these bonuses make falling into lava look better than running out of time, although the optimal policy is unchanged.
- **Two standard DQN fixes do not stop DQN getting stuck on shaped DoorKey** (`analysis/dqn_shaping_mechanism.py`, `results/shaping_why/mechanism_*.txt`, 3 seeds each):
  - Time-out as a real episode end: 0/30 greedy episodes reach the goal.
  - Double DQN: 0/30.
  - Both lower the over-estimate (best Q(start) 0.86 → 0.39–0.49), but the Q-values stay flat and the agents settle on "pick up the key, then drop it and pick it up again" (worth 0.198).
  - So over-estimation and time-out bootstrapping are not the main cause. The network's flat values are. Details: `docs/why_findings.md`.

## 14 Nov 2026: shaping-kinds runs — two lookup bugs found and fixed; 118 runs to redo

- **What happened:** of the 160 laptop runs, all 80 LavaCrossing runs crashed at the start, and 38 of the 60 DoorKey runs with a potential-based bonus crashed partway through. The 20 DoorKey step-penalty runs and 22 of the potential-based DoorKey runs finished normally.
- **Bug 1 (LavaCrossing): the state key depended on the platform.** The bonus is looked up by a hash of the pickled environment state. In LavaCrossing the agent's start position is a numpy array, which is 32-bit on Windows (numpy 1.x) and 64-bit on Linux. Same state, different bytes, different hash. Confirmed: casting the cloud start state to int32 gives exactly the laptop's hash.
- **Bug 2 (DoorKey): numpy cut keys short.** The keys were stored as fixed-length byte strings, and numpy drops trailing zero bytes. 3 of DoorKey's 1300 keys end in a zero byte, so those states could never be found. Runs that reached one crashed.
- **Bug 3 (bookkeeping): a crashed run looked finished.** The trainer wrote its summary file even on a crash, so the scorer counted crashed runs as "not solved". A first scoring this morning was therefore wrong for the potential-based DoorKey kinds. It was discarded before being written up.
- **Fixes:**
  - The key now depends only on the state's content (`scripts/state_keys.py`) and is stored as hex text.
  - Crashed runs record an `error` in their summary file. The runner reruns them and the scorer skips them.
  - The 38 old crashed runs were marked with `scripts/mark_crashed_runs.py`.
  - None of the earlier 420 runs (180 shaping, 240 reruns) crashed: no tracebacks in their logs.
- **Check:** `analysis/check_shaping_kinds_wrapper.py` (→ `results/shaping_kinds/wrapper_check.txt`). For every state and action of both games and all 4 kinds, it compares the training-time bonus and next state with the tabular MDPs, both as stored and with Windows-style 32-bit integers: all OK. The tabular MDPs, and so the H values, are unchanged (byte-identical rebuild).
- **Next:** 118 runs on the laptop (`run_rerun_set.py --kinds`): 80 LavaCrossing and 38 DoorKey.

## 15 Nov 2026: shaping-kinds runs done (Claim 3, step 4)

- **160 runs done** on the laptop, with no crashes. 118 of them were redone after the 14 Nov fix. Scored with all rules (`results/shaping/`; raw logs in `results/shaping_kinds_raw_logs.tar.gz`).
- **Result** (`analysis/shaping_kinds_runs.py` → `results/shaping_kinds/runs.txt`; `docs/claim3_shaping_strength_and_kinds.md`):
  - H gets the direction (faster / about the same / slower / unsolved, ±25% band) right in 7 of 20 cases. EPW gets 5 and 1/P(random optimal) gets 5. Strict (no band): 8 / 7 / 9. So no predictor is clearly better.
  - H is right on DoorKey where it is finite: the ideal potential-based bonus makes PPO 1.7× faster, and the step penalty makes PPO 3.7× and DQN 2× slower.
  - H = ∞ is wrong for PPO in 5 of 6 cases. PPO solves all four LavaCrossing bonuses that H calls impossible.
  - DQN: the ideal potential solves LavaCrossing, which DQN cannot solve without shaping (381k), and it does not get stuck on DoorKey. DQN gets stuck only with the authors' bonus and the noisy one, both of which have local bumps (`docs/why_findings.md`).

## 16 Nov 2026: Claim 3 rewritten in plain words; Claim 4 replaced by a test on our own tasks

- **Report:** Claim 3 was rewritten in simpler words around its tables (direct edit; the old version is in the doc's history).
- **Claim 4 changed** (agreed with the group lead): the old Claim 4 only checked the measuring tool (does our H match the authors'?). That work is done, and becomes the check on the H values. The new Claim 4 asks whether H predicts PPO/DQN difficulty on tasks we build, chosen so that H, EPW and 1/P disagree. Why: on BRIDGE MiniGrid, H and 1/P are almost the same number, so BRIDGE cannot show whether H adds anything. Details: `docs/claim4_custom_tasks.md`, `docs/claims_and_controls.md`.
- **Built 18 tasks** (`scripts/custom_envs.py`): 9 corridor tasks (S/M/L × Sparse/Coins/Trap, MiniGrid with BRIDGE's wrappers) and the 9 Figure 2 toy tasks (sparse/dense/delayed × T = 5, 10, 20).
  - Exact tables were built with the authors' `construct_mdp.jl` and checked against the live games (all OK).
  - Theory values come from the authors' Julia code (`results/custom_envs/theory.txt`).
- **Predictions written before training** (`docs/claim4_custom_tasks.md`):
  - Trap: H = ∞ on all sizes, while 1/P is the same as Sparse.
  - Coins: H much lower on M and L, while 1/P is the same as Sparse.
  - Delayed: same H as Dense, while EPW = T.
- **Trainer/runner:** `train_logged.py` handles the custom tasks, and `run_rerun_set.py --custom` runs the 360-run set. The analysis script `analysis/custom_runs.py` was written before the runs.

## 19 Nov 2026: Claim 4 runs (360) done; toy shortcut found and fixed

- **360 runs done** on the laptop, no errors. Scored (`results/custom/`; raw per-episode files stay on the laptop in `custom-all.tar.gz`).
- **Corridor results** (`docs/claim4_custom_tasks.md`):
  - Coins help on larger corridors, as H predicts and 1/P does not.
  - H's "impossible" for the Trap is wrong on S and M: PPO solves Trap as fast as Sparse.
  - Over the 9 corridors, EPW and 1/P rank tasks better than H.
- **Toy shortcut:** in the Figure 2 toys the correct action is always action 0, which a network learns once for all states, so PPO's greedy policy "solved" sparse T = 20 before any reward. Built shuffled-label toys (theory identical, checked with the authors' code) and sent 180 runs to the laptop.
- **Repo hygiene:** the first commit of the runs included 1,080 raw per-episode files (~150 MB), because `results/custom` was not in `.gitignore`. Amended that one commit (pushed minutes earlier) and force-pushed our branch; `.gitignore` now covers `results/custom`.

## 19 Nov 2026 (afternoon): shuffled-toy runs done; Claim 4 verdict

- **180 shuffled-toy runs done**, no errors.
- **Paper's Figure 2 argument holds in training:** PPO is only 1.2–1.8× slower with delayed rewards than with dense ones (EPW predicted 256× to 10¹¹×; H predicted no change). Delayed is much easier than sparse, as H says and EPW/1/P do not.
- **H overstates effect sizes by orders of magnitude**, and its "impossible" for the Trap is wrong.
- **DQN solves sparse T = 20 in 3 of 5 seeds**, but only with fast ε decay. It looks like directed search from its value estimates, not random play.
- **Over all 18 main tasks**, 1/P ranks difficulty best (PPO +0.92, DQN +0.80); H ranks worst (+0.16, −0.05).
- **Verdict:** partly supported (`docs/claim4_custom_tasks.md`). Added an effect-size table to `analysis/custom_runs.py` (after the runs; labelled as such).

## 19 Nov 2026 (evening): uncertainty, power, optional tests launched

- **Seed intervals for Claims 3 and 4** (`docs/uncertainty.md`): most findings are solid. Not solid: "authors' bonus slows PPO on DoorKey" (1.74× [0.80, 4.67]) and "bonuses speed PPO up on LavaCrossing" (0.60× [0.24, 1.29]); the report is softened accordingly. Claim 4: 1/P beats H in rank correlation beyond seed noise (+0.76 [+0.59, +0.93] PPO).
- **Power for Claim 2:** on the paper's own numbers, a random 96-task subset shows H > EPW significantly in under half of draws. MiniGrid alone (33 tasks) never does. So our 12-task result was expected to be "not significant" even if the paper is right.
- **Optional tests built and sent to the laptop** (110 runs, `run_rerun_set.py --extra`), predictions written first:
  - DQN bumps sweep on DoorKey (noise sd 0.01/0.03/0.05);
  - trap distance 5 and 8 on corridor M. H = ∞ at every distance, although a random player reaches the decoy in 46% / 15% / 3% of games.

## 20 Nov 2026: optional tests done (110 runs)

- **Bumps sweep** (`docs/why_findings.md`): DQN is unaffected at sd 0.01, 1.4× slower at 0.03, failing from 0.05. The "bumps" explanation holds in shape, with a threshold of about 1.5–2.5× the per-step signal (we predicted ~1×). H says impossible for all sizes (wrong at 0.01, 0.03); EPW follows the trend.
- **Trap distance** (`docs/claim4_custom_tasks.md`): DQN is slowed ~4× even at distance 8 (prediction wrong: the effect does not fade). PPO is never slowed and is even faster at distance 5. H is wrong everywhere.
- With 95% seed intervals (`analysis/optional_tests.py`). Experiments are now complete.

## 20 Nov 2026 (afternoon): hand-over material and README

- **Overview rewritten** (`docs/overview.md`): claims and verdicts, glossary, map of notes, fixed mistakes, what is left.
- **README rewritten** as the reproducibility guide: one row per result (command → output → note), setup and data, raw data, deviations D1–D16, bugs fixed, open items.
- **Our own tasks' tables now ship with the repo** (`data/custom_tables/`, 0.8 MB; toy tables in `data/custom_mdps/`). Checked: `custom_theory.py` and `trap_distance_random.py` reproduce their outputs exactly from these files alone.
- **Open item found:** a from-scratch rebuild of corridor S with `construct_mdp.jl` gave 12 states instead of 36. The checked tables are unaffected (they match the live games), but the build step is not yet scripted. To fix before the final package.
- **Table check rerun from the shipped tables** (`analysis/check_custom_envs.py`): same result as before, and it now also covers the 4 trap-distance tasks (all OK: tables match 2,000 random live games each).

## 27 Nov 2026: TA feedback; step-by-step report and findings sheet

- **TA feedback:** the long report was hard to follow in order. We wrote a shorter step-by-step report for the TA ("Effective Horizon Reproduction: What We Did, Step by Step", now `report/interim_report.md`: for each claim, the chain test → result → why → next test) and a personal findings sheet ("Our Findings So Far": 12 findings).
- **The TA suggested more MDPs if they add something.** Decision: no more plain MiniGrid tasks (on MiniGrid H ≈ 1/P, and even all 33 tasks cannot make Claim 2 significant). Instead:
  - **A (doing):** the authors' own shaped versions of tasks we already have unshaped runs for (30 MDPs). This reruns the paper's Table 3a with our own training on 13 games, instead of the dataset's numbers plus our 2 games.
  - **B (only if time allows, after a pilot):** a few Atari tasks where H and 1/P disagree most, on the GPU.

## 28 Nov 2026: results frozen; set A prepared

- **Snapshot:** all results so far (1,230 runs, 0 errors) frozen as a fallback, with checksums of all 68 result files. This is the fallback if the extra sets are not finished.
- **Rules from here on:** new runs only go to new folders (`results/shaping_bridge/`, `results/atari/`), and no existing output is overwritten.
- **Set A prepared** (`docs/claim3_authors_bonuses.md`, plan and predictions written before any run):
  - 30 of the authors' shaped MDPs, 600 runs (`run_rerun_set.py --bridge-shaped`), quickest first;
  - analysis `analysis/table3a_reruns.py`, written first and tested on the 2 pairs that already exist; a half-finished MDP is never counted.
  - On the dataset's own numbers for the 32 pairs, H predicts PPO's change well (Spearman 0.55 [0.21, 0.83]) and DQN's not (−0.06). Set A tests whether the PPO part survives our own runs.
- **Trainer:** `--device` added, default `cpu` (D17), so installing CUDA torch for the Atari set cannot move MiniGrid runs to the GPU.


## 29 Nov 2026: continuity check before starting set A

- **Plan checked and kept.** Set A answers the TA's "more MDPs only if they add something": it reruns the paper's own Table 3a test (the authors' bonuses, 14 games) with our training, where our Claim 3 verdict so far rested on 2 games. The analysis was fixed before the runs and runs correctly on the 2 pairs that exist.
- **Gap found in the 28 Nov steps:** the laptop folder is not a git clone (code has always reached it as tarballs), so `git checkout … && git pull` cannot work there. Its scripts were exactly the 20 Nov versions (checked by checksums). Only `run_rerun_set.py` and `train_logged.py` changed for set A; they were copied over directly, together with a new pre-flight check. The snapshot checksum step is not needed on the laptop: set A only writes to the new folder `results/shaping_bridge/`.
- **Pre-flight check** (`scripts/check_set_a.py`): all 30 set-A environments build, and 200 random episodes never beat the dataset's optimal return (on 10 easy MDPs random play reaches it exactly, so the success threshold is reachable). The dataset's optimal returns also match the exact tables for the 9 shaped MDPs we have (`~/data/bridge`). A 20k-step trainer smoke test on the cloud ran on the CPU and recorded `device_used`.

## 5 Dec 2026: set A done (600 runs) and analysed (Claim 3)

- **600 runs** of the authors' shaped MiniGrid MDPs on the laptop CPU, 0 crashes, all with `device_used` = cpu. Scoring redone in the cloud: identical. Raw logs in `results/shaping_bridge_raw_logs.tar.gz`.
- **Result** (`docs/claim3_authors_bonuses.md`, `results/table3a_reruns/output.txt`): H gets the direction of the bonus effect right more often than EPW and 1/P (PPO 18 / 12 / 11 of 32; DQN 15 / 7 / 5), but its rank correlation is not significant and weaker than the dataset's (PPO 0.37 [−0.16, +0.77] vs 0.55), and "no change" predicts the size better.
- **DQN:** every bonus that pays for picking up the key stops it (11 of 12 pairs); door-only and distance bonuses never do.
- **Predictions:** 1 partly right, 2 right, 3 wrong for PPO (H's "much harder" held on 4 of 6 games), 4 right.
- **Suggested Claim 3 verdict with set A added:** partly supported (direction yes, size and ranking no).
- **Docs updated with set A** (same structure and word count): the step-by-step TA report gets Claim 3 "Step 6" and the verdict "partly supported" (4,227 → 4,224 words); the findings sheet updates findings 7 and 11. Set B (Atari) is on hold until the group decides.

## 10 Dec 2026: release

- **Set B (Atari on a GPU) dropped** for lack of time before the poster session; the coding part of the project is closed.
- **Repository cleaned up for release:** notes moved to `docs/`, one README with a command for every result, MIT licence, raw per-episode logs published as a GitHub release, and an AI-use statement in the README.

- **Reproduction check before release** (all analysis scripts re-run in a clean copy and compared with the saved outputs):
  - identical: Tables 1–2, Table 2 on the reruns, set A, seed intervals (with the raw logs extracted), power, random-play baseline, zero-compute checks (one printed list of tied game names comes out in a different order);
  - fixed: `scikit-learn` was missing from `setup/requirements-analysis.txt`;
  - fixed: `custom_runs.py` had started to include the two trap-distance layouts in its main test set once they were added to the task table; it now selects the 9 pre-registered corridors again and reproduces its saved output exactly;
  - the Claim 3 theory scripts now stop with a clear message when the built MDPs they need are missing, instead of printing empty values.
