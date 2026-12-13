# Check of the poster numbers and the handoff notes

*13 Dec 2026, before printing (poster session Tue 15 Dec, morning). Every number in the handoff notes of 13 Dec was traced to a file in this repository. Sections 1–5 check the poster wording as the handoff quotes it. Later the same day the poster PDF, `FACTS.md` and `HANDOVER.md` were shared (not in the repository); sections 6 and 7 check them line by line. Three new zero-compute tests were added (section 3). Nothing here needed new training.*

## Summary

- **Most numbers are right.** All of 1.00× / 1.03×, +0.10 to +0.15, Spearman 0.99, 18 / 12 / 11 of 32, 47 tasks, 1,830 runs, 46%, 1.2–1.8× and "4 tasks" trace to a repository file.
- **Two of the handoff's suggested fixes are themselves wrong:**
  - 6.7× is supported and should stay.
  - 46% holds for all three corridor sizes, not only the medium one.
- **One headline needs changing for a new reason: H's lead on bonus direction (Claim 3).**
  - For PPO the lead is not significant when resampled by game.
  - For DQN, the constant guess "slower" beats H.
  - 1/P predicts "no change" for every bonus pair, so it cannot compete there.
- **One wrong detail in the handoff:** "18 corridor tasks" should be 9 corridors + 9 toys.
- **The poster PDF (section 6):** besides the panel 03 headline, panel 01's chart needs labels. Its blue dots are both algorithms, but the orange dataset points are DQN only.
- **No GPU is needed** (section 5).

## 1. The five items of the handoff review

| # | Poster text (as quoted) | What the repository says | Verdict | Change before printing |
|---|---|---|---|---|
| 1 | "Dataset DQN off: 6.7×, dataset ÷ paper, 98 tasks"; lesson 02 "DQN steps 6.7× apart" | `results/dataset_comparison/output.txt:30`: DQN, both solved n = 98, median dataset/paper 6.67; `docs/dataset_comparison.md:12`: "6.7× higher (93 / 98 MDPs)" | **Supported.** The handoff's "switch to 8×" is wrong: 8× is a different comparison (see below) | Keep. In lesson 02 say between what: "paper and dataset DQN steps 6.7× apart". If the Claim 1 badge says "about 8× off", label it "vs our reruns" or change it to 6.7× so the poster doesn't show two different gap sizes |
| 2 | "delayed rewards slow PPO 1.2–1.8×" | `results/custom_envs/runs.txt:65,67,69`: delayed ÷ dense, shuffled toys, 1.19 / 1.34 / 1.76 for T = 5 / 10 / 20; seed intervals [1.13, 1.31], [1.12, 1.59], [1.47, 2.25] (`results/uncertainty/output.txt:68,70,72`) | **Supported**, all three intervals exclude 1 | Keep. Optionally "1.2–1.8× (paths of 5–20 steps)" |
| 2b | Panel 01 chart label "DATASET: NEVER SOLVED · 4 TASKS" | `results/table2_reruns/output.txt:59` "[dataset unsolved: 4]": DoorKey-8x8, Empty-16x16, FourRooms, ObstructedMaze-1Dl are `inf` in the dataset's DQN column; paper and our reruns solve all 12 | **Supported** for the DQN chart | "never solved" → "unsolved in 5M steps": `inf` means not solved within the paper's 5M budget |
| 3 | "46% of random games take the decoy" | Exact (new, `results/custom_envs/decoy_exact.txt`): 46.4% / 46.3% / 46.3% for the S / M / L corridors, decoy 2 cells behind the start; 14.6% and 3.2% at 5 and 8 cells (medium corridor). H = ∞ at every distance | **Supported for all three main Trap tasks.** The handoff's "medium corridor only" is too narrow | Add "(decoy 2 cells behind the start)" |
| 4 | Panel 03 headline "H calls which way bonuses act." | Counts right (`results/table3a_reruns/output.txt:62,86`: PPO 18 / 12 / 11, DQN 15 / 7 / 5 of 32), but the new test (section 3.1) shows the PPO lead is within chance, 1/P always predicts "no change", and for DQN the guess "slower" scores 21 | **Overstated** | e.g. "H calls a bonus's direction more often than EPW or 1/P (18 vs 12 and 11 of 32), but not significantly. Not its size." |
| 5 | Footer "we reran the authors' own training code" undersells the work | 47 = 23 MiniGrid + 24 toy MDPs (`docs/own_effective_horizon.md:10-11`; `results/own_effective_horizon/output.txt:50-51`); bugs fixed: README "Bugs we found" | **Numbers right; one detail wrong in the handoff:** the 18 tasks are 9 corridors + 9 relabelled toys (`results/custom_envs/runs.txt:2`), not "18 corridor tasks" | e.g. "Ours: H implementation (matches the authors' k and EPW on 47 MDPs), metric code, 1/P baseline, 18 tasks built to split the predictors, 4 bugs in our pipeline found and fixed" (README lists them) |

**The three "dataset DQN gap" numbers.** They answer different questions; label whichever the poster shows.

| Comparison | Tasks | Median gap | Source |
|---|---|---|---|
| dataset ÷ paper, all benchmarks | 98 solved in both | **6.7×** (93 of 98 higher) | `results/dataset_comparison/output.txt:30` |
| dataset ÷ paper, MiniGrid only | 17 | 10.4× | same file, line 33 |
| dataset ÷ our reruns (R3) | 8 of our 12 (the dataset leaves 4 unsolved) | **8.5×** (printed as ours ÷ dataset = 0.12×) | `results/table2_reruns/output.txt:59` |

So "about 8× higher than both" (`README.md:17`, fixed in this branch) and "about 8× the paper's" (`report/interim_report.md:189`) mix two comparisons. On the same 8 tasks, the dataset is 11× the paper and 8.5× our reruns.

## 2. Claims table and talking points (handoff sections 1 and 5)

| Statement | Check | Source |
|---|---|---|
| About 1,830 runs | Right: 240 + 370 + 600 + 620 `meta.json` files | `results/{reruns,shaping,shaping_bridge,custom}/` |
| Reruns 1.00× PPO, 1.03× DQN | Right (R3 vs paper, n = 11 / 12) | `results/table2_reruns/output.txt:56,58` |
| H leads EPW by +0.10 to +0.15 under all 7 rules; every interval includes 0 | Right (PPO +0.11 to +0.15, DQN +0.10 to +0.15) | same file, lines 85, 89 |
| Even all 33 MiniGrid tasks never reach significance | Right | `results/power_claim2/output.txt:9-10` |
| H ranks MiniGrid tasks like 1/P (Spearman 0.99) | Right. Strictly it is the bound T²A^H against 1/P over the 33 BRIDGE MiniGrid tasks | `results/why_random_baseline/output.txt:3` |
| Paper's Table 3a: EPW beats H for DQN (0.70 vs 0.35) | Right, as typed in from the paper. The paper's text was not re-read here (arXiv is not reachable from this sandbox): have the page at hand | `results/table3a_reruns/output.txt:3` |
| "The closest alternative rule gives 0.18×" | **Slightly off:** the closest is R4 at 0.19×; 0.18× is R7, the code's 10k-step check. Both are about 5× off, so the argument stands | `results/table2_reruns/output.txt:59` (also `report/interim_report.md:48`) |
| Appendix G.1 names the generalisation limit (Pong-30) | Not checked against the paper (not reachable here); the repository cites it in `docs/claims_and_controls.md:19` | – |
| DQN solved the 20-step sparse toy in 3 of 5 seeds | Right (ε decay 500k: 3 of 5; 5M: 0; PPO: 0 of 10) | `results/custom/runs_scored.csv` |
| "Every key-pickup bonus stops DQN (11 of 12)" | Numbers right, wording contradicts itself: the 12th pair (DoorKey-5x5 OpenDoors+Pickup) is solved, 11× slower. Say "11 of 12" | `docs/claim3_authors_bonuses.md:61`, `report/interim_report.md:128` |

## 3. New tests (no training)

### 3.1 Is H's lead on bonus direction more than chance? (Claim 3)

`analysis/claim3_direction_test.py` → `results/table3a_reruns/direction_test.txt`. It uses the same 32 pairs and the same direction rule as `table3a_reruns.py` (imported, not copied). It adds intervals that resample games, an exact sign-flip test over the 14 games, and constant guesses that need no theory. The comparison with EPW and 1/P was fixed in advance (prediction 1 in `docs/claim3_authors_bonuses.md`), so the one-sided p-value applies to it.

| Rule R3 | H | EPW | 1/P | always "same" | always "faster" | always "slower" |
|---|---|---|---|---|---|---|
| PPO, pairs right of 32 | **18** | 12 | 11 | 11 | 10 | 11 |
| DQN, pairs right of 32 | 15 | 7 | 5 | 5 | 6 | **21** |

| H minus … | PPO: difference [95%, by game]; sign-flip p one-sided | DQN |
|---|---|---|
| EPW | +6 pairs, +0.19 [−0.14, +0.45]; p = 0.19 | +8, +0.25 [+0.04, +0.49]; p = 0.055 |
| 1/P | +7, +0.22 [−0.14, +0.52]; p = 0.16 | +10, +0.31 [+0.10, +0.56]; p = 0.018 |
| best constant guess | +7 vs "same" (p = 0.16) | **−6 vs "slower"** (two-sided p = 0.29) |

What this shows:
- **PPO: the lead is within chance.** 18 vs 12 could easily arise if H and EPW were equally good. R1 gives the same picture (16 vs 10 and 11).
- **1/P hardly sees these bonuses.** It predicts "no change" for all 32 pairs, so its 11 is the "always same" score.
  - P is identical for 23 pairs.
  - For the 9 door-opening bonuses it falls slightly (1/P up 6–15%), still inside the 25% band. A random game that closes a door again no longer gets the best shaped score.
- **EPW never predicts "slower"** (10 faster, 22 same). H is the only predictor that can call a slowdown, and that is where most of its extra hits come from:
  - against EPW, 8 of H's 13 extra hits for PPO are pairs the bonus slowed or left unsolved; 4 are speed-ups that EPW called "same";
  - for DQN, 11 of its 12 extra hits are slowed or unsolved pairs;
  - where EPW is right and H is wrong, it is mostly a pair where nothing changed but H predicted a change (PPO 6 of 7, DQN 2 of 4).
- **DQN: the bonuses mostly hurt.** 21 of 32 are slower or unsolved within 2M, so always guessing "slower" beats every predictor.
- With 14 games, percentile intervals run too narrow. The exact sign-flip p is the safer guide: for DQN vs EPW the interval excludes 0, but p = 0.055.

Suggested Claim 3 wording: *"Partly supported: on the authors' bonuses H calls the direction more often than EPW or 1/P, but the lead is not significant (PPO, by game), 1/P cannot respond to these bonuses at all, and for DQN, where bonuses mostly hurt, guessing 'slower' does better. H does not predict the size."* Whether "partly" still fits is the group's call. By the pre-registered rule ("holds" needs an interval above 0 and H ahead on direction), PPO is not a clear "holds".

### 3.2 Where does H beat 1/P? Per benchmark, on the paper's own numbers (Claim 2)

`analysis/benchmark_h_vs_random.py` → `results/zero_compute_checks/benchmark_h_vs_random.txt`. It splits part A of `zero_compute_checks.py` by benchmark and adds intervals that resample games.

| Paper's numbers (G.4) | EH | 1/P | EPW | EH − 1/P [95%] | EH − EPW [95%] |
|---|---|---|---|---|---|
| Atari PPO (37 solved, 39 games) | 0.73 | 0.63 | 0.43 | +0.10 [−0.11, +0.29] | **+0.30 [+0.06, +0.63]** |
| Atari DQN (49) | 0.71 | 0.46 | 0.38 | +0.25 [−0.04, +0.45] | **+0.33 [+0.08, +0.54]** |
| Procgen PPO (32, 14 games) | 0.87 | 0.91 | 0.87 | −0.04 [−0.17, +0.05] | −0.00 [−0.13, +0.11] |
| Procgen DQN (42) | 0.81 | 0.88 | 0.87 | −0.07 [−0.22, +0.05] | −0.06 [−0.17, +0.04] |
| MiniGrid PPO (26, 12 games) | 0.91 | 0.89 | 0.85 | +0.02 [−0.03, +0.07] | +0.06 [−0.07, +0.14] |
| MiniGrid DQN (26) | 0.78 | 0.81 | 0.69 | −0.03 [−0.11, +0.01] | +0.08 [−0.05, +0.27] |
| All PPO (95, 65 games) | 0.81 | 0.69 | 0.69 | +0.13 [+0.01, +0.25] | +0.13 [+0.02, +0.24] |
| All DQN (117) | 0.74 | 0.59 | 0.58 | +0.15 [−0.02, +0.31] | +0.16 [+0.02, +0.29] |

What this shows:
- **The paper's advantage of H lives in Atari.** On Atari, H beats EPW clearly (+0.30 / +0.33). On MiniGrid and Procgen, H, EPW and 1/P are about level.
- This explains our Claim 2 result: retraining MiniGrid could only ever show "right direction, not significant". The power check already says so.
- **Against 1/P, even Atari is not decisive:** +0.10 (PPO) and +0.25 (DQN), but both intervals include 0. On Procgen, 1/P is slightly ahead.
- The dataset's numbers give the same pattern, with smaller Atari leads.
- These are the paper's and the dataset's training numbers, not runs of ours. Our MiniGrid reruns matching the paper (1.00× / 1.03×) are the reason to trust the paper's column over the dataset's.

Talking point for "why only MiniGrid?": *"Atari is where H separates from the older bounds. On the paper's own Atari numbers H beats EPW clearly, but beats the random-play count only by a margin within noise. Retraining Atari would test whether those numbers reproduce. That needs image networks and GPUs, which was out of scope."*

### 3.3 Exact decoy rates (Claim 4)

`analysis/decoy_exact.py` → `results/custom_envs/decoy_exact.txt`. It computes by dynamic programming what `trap_distance_random.py` estimates from 20,000 games, now for all corridor sizes.
- **Decoy 2 cells behind the start:** 46.4% / 46.3% / 46.3% of random games reach it (S / M / L).
- **5 and 8 cells behind:** 14.6% and 3.2% (the sampled estimates were 15.1% and 3.2%).
- **Method check:** the goal column reproduces P(random optimal) of `results/custom_envs/check.txt` for all 10 tables.

## 4. Do the results regenerate?

The scripts below were rerun from the repository in a fresh Python 3.12 environment and their output compared byte by byte with `results/`. This was done twice:
- with the frozen versions (pandas 2.3.3, scipy 1.15.3);
- with the original `setup/requirements-analysis.txt`, which left pandas and scipy unpinned, so a TA installing today gets pandas 3.0.6 and scipy 1.17.1.

The warnings printed on stderr were the same in both.

| Script | Output | Result |
|---|---|---|
| `compare_paper_dataset.py`, `why_random_baseline.py`, `table2_reruns.py`, `table3a_reruns.py`, `custom_runs.py`, `own_eh_table2.py`, `figure2_synthetic.py`, `trap_distance_random.py`, `power_claim2.py` | their files in `results/` | **Identical** |
| `zero_compute_checks.py` | `results/zero_compute_checks/output.txt` | Identical numbers. With the frozen versions, the order of tied games in the printed list of largest clusters differs (line 1); with the unpinned install the file is identical |
| `custom_theory.py` | `results/custom_envs/theory.txt` | Identical, but only after installing `gymnasium` and `minigrid`, which `setup/requirements-analysis.txt` did not list (added in this branch) |
| `optional_tests.py`, `own_effective_horizon.py`, `shaping_runs.py`, `shaping_kinds_*`, `seed_bootstrap.py`, DQN "why" scripts | – | Not run: they need the BRIDGE subset from Zenodo (not reachable here), Julia, or the raw logs from the release, as the README says |

## 5. GPU / Colab?

**Not needed.**
- The poster prints tomorrow, and every new test above uses existing numbers.
- What a GPU would buy is retraining a few BRIDGE Atari tasks, to check whether the paper's Atari numbers (where H and 1/P differ, section 3.2) reproduce.
- That is the honest remaining gap, but it is expensive. One task is 20 runs (2 algorithms × 2 settings × 5 seeds) of up to 5M steps. The frame-skip of 30 makes stepping the emulator CPU-bound even with a GPU, so a rough estimate is tens of GPU-hours per task.
- That is not realistic before the 18 Dec report and not needed for it. Put it in "future work".

## 6. The poster itself, line by line (PDF of 13 Dec)

The PDF is one image with a text layer. Every text block and every plotted value was read off the image and compared with the files named below.

**Applied on 13 Dec.** All "Must" and "Should" changes below are in the revised poster PDF (an edited copy of the image, in the poster's own fonts, Geist and Geist Mono). The "Optional" ones are not. The revised PDF has no OCR text layer. Later the same day, the group dropped the panel 03 caption addition to keep the panel short (its numbers stand; say them aloud if asked) and changed the header from "Autumn 2026" to "Fall 2026", which is UZH's own name for the semester.

### Must change before printing

| Where | Poster says | Problem | Change to |
|---|---|---|---|
| Panel 03 headline | "H calls which way bonuses act. Not how much." | Breaks `FACTS.md` wording rule 2 ("18 of 32 is just over half … not 'H predicts the direction'"). The lead is also not significant (section 3.1) | "H calls the direction more often. / Not reliably. Not how much." ("Not significantly" would be wrong for DQN against 1/P, p = 0.018; "reliably" covers both: within chance for PPO, beaten by a constant guess for DQN) |
| Panel 01 chart | Blue "Our reruns": 23 points, both algorithms (the dots at 1k, 16k, 36k, 70k and 835k paper steps exist only in the PPO column). Orange "Published dataset": DQN only (8 points + 4 triangles). Nothing says so | A reader takes the dataset as off for both algorithms. For PPO the dataset matches the paper (median dataset ÷ paper 1.00 over 89 tasks, `results/dataset_comparison/output.txt:25`) | Label "Published dataset (DQN)" and "Our reruns (PPO + DQN)", or plot only the 12 DQN reruns |
| Panel 01 band | "DATASET: 'NEVER SOLVED' · 4 TASKS" | `inf` in the dataset means not solved within the paper's 5M steps | "DQN DATASET: UNSOLVED IN 5M STEPS · 4 TASKS" |

### Should change (one line each)

| Where | Poster says | Problem | Change to |
|---|---|---|---|
| Panel 03 caption | – | The chart alone suggests H is good at direction | Add: "PPO's lead is within chance (p = 0.19); for DQN, always guessing 'slower' scores 21 of 32." |
| Panel 03 chart | Dotted "HALF" line | `HANDOVER.md` says to draw no chance line: there are four outcomes, so there is no 50% level. The useful reference is the best fixed guess: PPO 11 ("same"), DQN 21 ("slower") | Remove it, or mark the fixed guesses instead |
| Panel 04 caption | "not EPW's 10¹¹×" | EPW predicts 256× / 2.6×10⁵× / 2.8×10¹¹× for lengths 5 / 10 / 20. 10¹¹ is only the length-20 case (`results/custom_envs/runs.txt:65-69`) | "not EPW's up to 10¹¹×" |
| Panel 04, Coins row | "PPO 11× faster on large" | The panel shows EPW's size error but not H's, although "overstates effect sizes" is part of the Claim 4 verdict. Here H predicts 1.5×10⁶× faster (`runs.txt:63`) | "PPO 11× faster on large (H: 10⁶×)" |

### Optional

- 46% (tile and blue box): "(decoy 2 cells behind the start)". The Trap drawing already shows the distance.
- Panel 01 axes: a decade on the y-axis is about a quarter of a decade on the x-axis. So y = x runs at about 14°, and every gap looks 4× smaller than it is. Equal decades would make y = x a 45° line.

### Talking points this check turned up

- **Two blue dots sit near the 10× line.** These are Empty-5x5: PPO 5.2× and DQN 24× the paper. The code's rule needs 100 finished games, so on this easy task it measures the time to play 100 games (about 5,300 steps), not learning (`report/interim_report.md`, Claim 2). The median ratios (1.00× / 1.03×) are not affected.
- **Coins: H is right on the medium and large corridors.** On the small one it predicts 2.8× harder, and nothing changes (`runs.txt:39,59`). EPW gets the same two right (it says "easier" for all three sizes). So Coins separates H and EPW from 1/P, which says "same", not H from EPW.
- **Large Trap:** PPO doesn't solve it within 2M, though it solves the large Sparse corridor (1.08M steps). There H's "impossible" matches; "fooled" applies to the small and medium traps.
- **Decoy further away:** at 8 cells only 3.2% of random games reach the decoy, and H still says impossible. Random play reaches the goal even less often (0.05% in the medium corridor, `results/custom_envs/decoy_exact.txt`).
- **"R2 Paper's text rule":** strictly, the text describes R6 = R1 or R2. After aggregation R6 equals R2 on 22 of 24 task–algorithm pairs (the other 2 differ by less than 0.5%), so the chart is fine.

### Checked and right

- **Header and tiles:** title and subtitle (1,830 runs), method line, and all four tiles (1.00×; 6.7× over 98 tasks; 0–2%; 46%).
- **Panel 00:** H = k + log_A m, T²·A^H, and the definitions of EPW and 1/P. The tree has 3 actions, 9 two-step sequences and 3 random games each.
- **Panel 01:** the caption (240 reruns, 1.00× / 1.03×) and every plotted point, against `results/reruns/aggregated.csv` and G.4.
- **Panel 02:** all 8 plotted intervals match `results/table2_reruns/output.txt` within reading precision. "+0.10 to +0.15 under all 7" and "every interval crosses 0" are right.
- **Panel 03:** the bars (18 / 12 / 11 and 15 / 7 / 5) and "11 of 12".
- **Panel 04:** 11× on large Coins; PPO solves the small and medium Trap; 1.2–1.8×; +0.92 / +0.36 / +0.16 on the 18 designed tasks, with the required caveat.
- **Bottom:** the blue box; lessons 01–03 ("6.7× apart overall" already says between what); limits; references (arXiv 2304.09853, Zenodo 10966777, commit 1a83eb7); and the AI-use line.

## 7. FACTS.md and HANDOVER.md

Almost every number in `FACTS.md` traces to the file it names. Corrections:

| Where | Says | Should say | Source |
|---|---|---|---|
| FACTS §4, "Why is the dataset 8× off?" | "the closest gives 0.18×" | "the closest rule (R4) gives 0.19×". 0.18× is R7, the 10k-step greedy check | `results/table2_reruns/output.txt:59` |
| FACTS §2 rule 9 and §4; HANDOVER §2, Claim 1 | "Dataset 8×", "about 8× higher" | The poster says 6.7×. Say which comparison: 6.7× the paper's (98 tasks), 8.5× our reruns (8 tasks) | section 1 |
| FACTS §1, bump test | "bump size 0.01 / 0.03 / 0.05 / 0.10" | These are the noise sd. The typical bump is √2 larger (0.014 / 0.042 / 0.071 / 0.141), against a true per-step rise of 0.029 | `results/optional_tests/output.txt`, section 1 |
| HANDOVER §4 | "No 'chance' line" | The poster's HALF line works as one (section 6) | – |

`FACTS.md` (10 Dec) predates the Claim 3 test. Add: "H's lead on direction is not significant for PPO (one-sided p = 0.19 vs EPW); for DQN, always guessing 'slower' scores 21 of 32" (`results/table3a_reruns/direction_test.txt`).

This check also fixed two small errors in the repository's docs:
- **"In every run".** `docs/claim1_2_reruns.md` and `docs/why_findings.md` said R6 equals R2 and R8 equals R3 "in every run". Per run, each pair differs in 44 of the 240 runs, all DQN and mostly with the slow ε decay. The aggregated numbers are identical (R8) or within 0.5% (R6), so no conclusion changes.
- **A stale interval.** `docs/claim1_2_reruns.md` quoted the DQN R3 interval as [−0.02, +0.63]; the current output says [−0.03, +0.69], which is the one the poster uses.

## 8. Changes in this branch

- New: `analysis/claim3_direction_test.py`, `analysis/benchmark_h_vs_random.py`, `analysis/decoy_exact.py` and their outputs; this note.
- `README.md`: the dataset-gap sentence and the reproduce tables (new scripts).
- `docs/overview.md`: the dataset-gap sentence, "every key-pickup bonus (11/12)" → "key-pickup bonuses (11 of 12)", and the reading-order table.
- `setup/requirements-analysis.txt`: added `gymnasium` and `minigrid` (needed by `custom_theory.py`), and pinned pandas and scipy to the tested versions.
- `docs/claim1_2_reruns.md`, `docs/why_findings.md`: "R6 equals R2 / R8 equals R3 in every run" corrected (section 7), and the stale DQN R3 interval.
- `docs/poster_check.md` (13 Dec, later): the panel 03 headline is "Not reliably" instead of "Not significantly" (see the table in section 6), and the fixes are marked as applied to the poster.
- Not changed: `report/interim_report.md` (dated, already given to the TA). Its line 189 ("about 8× the paper's") and line 48 ("0.18×") should be corrected in the final report.
