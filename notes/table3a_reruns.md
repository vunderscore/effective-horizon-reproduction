# Set A: the paper's Table 3a with our own training runs (Claim 3)

*Plan and predictions written 28 Nov 2026, before any set-A run. Analysis: `analysis/table3a_reruns.py` (also written before the runs) → `results/table3a_reruns/output.txt`. Runs: `python scripts/run_rerun_set.py --bridge-shaped --jobs 10` → `results/shaping_bridge/`.*

## Why

Our Claim 3 verdict ("not supported") rests on 2 games (DoorKey-6x6, LavaCrossing) and on our own bonus variants. The paper's Table 3a uses the authors' own bonuses on all 33 MiniGrid games, and so far we have only checked it with the dataset's numbers. Set A reruns the paper's actual test with our own training: the authors' shaped versions of every game for which we already have unshaped runs.

## Design

- **32 pairs from 14 games:** 30 new shaped MDPs (600 runs: 2 algorithms × 2 settings × 5 seeds) plus 2 already run (DoorKey-6x6 key/door bonus and LavaCrossing distance bonus, c = 1 in the dose-response set).
- **Bonus types** (authors', Appendix E.3): Distance (closer to the goal, ignoring walls), Pickup (first key pickup), OpenDoors (opening a door), and OpenDoors + Pickup.
- **Unshaped runs are reused** from the frozen snapshot (`results/reruns`, and c = 0 in `results/shaping`). Same trainer, same settings, same CPU-only setup, so shaped ÷ unshaped is a clean comparison.
- **Metrics as in the paper:** Spearman and median ratio between predicted change (A^ΔH) and measured change, on pairs solved with and without shaping. Added: EPW, 1/P and "no change" as competitors; 95% intervals resampling whole games; the direction scorecard on *all* pairs, including the ones the paper's filter drops; rule R3 (the code's rule, which matches the paper) with R1 as a check; the same metrics on the dataset's numbers.

## What the dataset says for these 32 pairs (computed before the runs)

| Algorithm | Pairs in the paper's filter | H Spearman [95%] | EPW | 1/P | Median ratio H / no change | Direction right, all pairs: H / EPW / 1/P |
|---|---|---|---|---|---|---|
| PPO | 27 (13 games) | **0.55 [0.21, 0.83]** | −0.24 | −0.28 | 3.0 / 2.8 | **20** / 5 / 4 of 31 |
| DQN | 19 (10 games) | −0.06 [−0.59, 0.48] | 0.44 | −0.04 | 2.3 / 1.4 | 10 / 10 / 5 of 26 |

So on the dataset's numbers, the authors' bonuses support the paper for PPO and not for DQN. That is the same split as our earlier dataset check.

## Predictions

1. **The key question: does PPO's support survive our own runs?**
   - *Paper holds for PPO:* our H Spearman stays at 0.3 or more, with an interval above 0, and H beats EPW and 1/P on direction. Claim 3 then becomes "holds for PPO on the authors' bonuses; fails for DQN and for other bonus designs".
   - *Dataset artefact:* it falls to around 0 or below. Claim 3 then stays "not supported", now on 14 games.
   - Our guess: weaker than the dataset, because the dataset's numbers are odd elsewhere. On DoorKey-6x6 the dataset says the key/door bonus makes PPO about 6× faster; we measured 1.7× slower.
2. **DQN fails with the key/door bonuses** (Pickup, OpenDoors) on games it solves without shaping, as on DoorKey-6x6. Those bonuses are bumpy: one-off payments at fixed spots. We expect DQN to do better with the Distance bonus, which changes more smoothly.
3. **H is fooled by the Distance bonus on key/door games.** H jumps to 13–27 on DoorKey-5x5/6x6/8x8, KeyCorridor and ObstructedMaze, and from 3.0 to 12.8 on LavaGapS6, so H says these become far harder. We predict PPO still solves at least 3 of these 6 within 2M steps (the dataset says 4 of 6).
4. **H stays the best predictor of the size of the change only if prediction 1 holds.** Otherwise "no change" stays closest in size, as in the paper and in all our earlier checks.

## Compute

600 runs on the laptop CPU. The quickest MDPs run first, so results arrive MDP by MDP. The runs most likely to hit the 2M cap (the DoorKey-8x8 and ObstructedMaze bonus versions) run last. Estimate: 35–60 h with 10 parallel jobs. The 240 reruns took 19 h, and this set has more runs that hit the cap.

If time runs out, the analysis uses whatever MDPs are complete. It lists unfinished pairs as pending and leaves them out; a half-finished MDP never enters a result.

## Results (5 Dec 2026; all 600 runs, 0 crashes, all on the CPU)

**Result: with the authors' own bonuses on 14 games, H is the best of the three predictors at saying *which way* a bonus moves training (PPO 18 of 32 pairs, DQN 15 of 32; EPW and 1/P 5–12). But its rank correlation with the size of the change is weaker than on the dataset's numbers and not significant (PPO 0.37 [−0.16, +0.77]), and "no change" still predicts the size better. A bonus that pays for picking up the key breaks DQN almost everywhere.**

Source: `analysis/table3a_reruns.py` → `results/table3a_reruns/output.txt` (rule R3; R1 as a check). The laptop's scoring was redone in the cloud and is identical (all 600 runs, all rules).

| | PPO (our runs) | PPO (dataset, same pairs) | DQN (our runs) | DQN (dataset) |
|---|---|---|---|---|
| Pairs in the paper's filter | 24 (14 games) | 27 (13 games) | 20 (13 games) | 19 (10 games) |
| Spearman H [95%, by game] | **0.37 [−0.16, +0.77]** | 0.55 [+0.21, +0.84] | 0.24 [−0.33, +0.73] | −0.06 [−0.58, +0.46] |
| Spearman EPW / 1/P | 0.32 / 0.18 | −0.24 / −0.28 | 0.33 / 0.38 | 0.44 / −0.04 |
| Median ratio H / no change (closer to 1 = better size) | 1.94 / **1.33** | 3.02 / 2.77 | 5.17 / **1.54** | 2.34 / 1.43 |
| Direction right, all 32 pairs: H / EPW / 1/P | **18** / 12 / 11 | – | **15** / 7 / 5 | – |
| Pairs the filter drops: shaping breaks / rescues | 8 / 0 | | 11 / 1 | |

How to read it: Spearman asks whether H puts the 24 bonus effects in the right order; the median ratio asks how far off H's predicted size is (1 = exact). R1 gives the same picture (PPO H 0.33, DQN H 0.36).

### Predictions checked

1. **Does PPO's support survive our runs? Partly.** H's Spearman is 0.37 (we said 0.3 or more counts as holding), but the interval includes 0, so not the clear "holds" we defined. It is weaker than the dataset's 0.55, as we guessed. H does beat EPW and 1/P on direction (18 vs 12 and 11 of 32), which was the other half of the "holds" test.
2. **DQN fails with key/door bonuses: right, and sharper than predicted.** Every bonus that pays for *picking up* the key stops DQN within 2M steps (11 of 12 such pairs; the 12th, DoorKey-5x5 OpenDoors+Pickup, is 11× slower). The door-only bonus never does (7 of 7 solved, 0.66–1.9×). So the trigger is the pickup bonus, which can be collected again by dropping and re-picking the key: the same loop we found on DoorKey-6x6 (`notes/why_findings.md`). The smooth Distance bonus never stops DQN (all 13 solved).
3. **H fooled by the Distance bonus on key/door games: wrong for PPO, mixed for DQN.** H jumps to 13–27 on these 6 games. PPO fails 4 of 6 within 2M (DoorKey-5x5, 6x6, 8x8, ObstructedMaze; solves KeyCorridor and LavaGap), so H's "much harder" was right for PPO more often than we expected (we predicted PPO solves at least 3; it solved 2). DQN solves all 6, 0.56–3.25× its unshaped time, where H predicts millions of times slower.
4. **"No change" stays closest in size: right** for both algorithms (1.33 vs H 1.94 for PPO; 1.54 vs 5.17 for DQN).

### What this means for Claim 3

- On the authors' own bonuses, H carries real information about the **direction** of a bonus's effect, more than EPW or 1/P. That is the part of the paper's Table 3a that survives our runs.
- It does not reliably rank or size the effects: correlations are not significant and smaller than the dataset's, and predicting "no change" is closer in size.
- The failures follow two patterns we had already seen: DQN gets stuck on bonuses it can collect repeatedly, which no task measure sees; and H's "impossible" can be right (PPO, Distance bonus on key/door games) or wrong (DQN on the same games; PPO on LavaCrossing), depending on the learner.
- Suggested verdict, with set A added: **partly supported** (direction yes, size and ranking no), instead of "not supported".
