# How sure are we? Seed intervals (Claims 3, 4) and statistical power (Claim 2)

*19 Nov 2026. Scripts: `analysis/seed_bootstrap.py` → `results/uncertainty/output.txt`; `analysis/power_claim2.py` → `results/power_claim2/output.txt`.*

## Claims 3 and 4: seed intervals

**Result: most findings survive seed noise. Two do not: "the authors' bonus slows PPO on DoorKey" and "bonuses speed PPO up on LavaCrossing" are possible but not certain.**

How: for every task, algorithm and setting, redraw the 5 seeds with replacement and recompute the number exactly as reported (rule R3, median over seeds, best of 2 settings). 2,000 resamples; 95% intervals. This covers run-to-run noise only. The tasks themselves were chosen by us, not sampled. With only 5 seeds, the intervals are rough.

Solid (the interval excludes "no change"):

| Finding | Ratio of steps [95% interval] |
|---|---|
| Ideal bonus speeds PPO up on DoorKey | 0.59 [0.29, 0.78] |
| Step penalty slows PPO / DQN on DoorKey | 3.67 [1.40, 5.03] / 1.97 [1.79, 2.21] |
| Authors' bonus (any strength) stops DQN on DoorKey | unsolved in 100% of resamples (c = 1, 2) |
| Bonuses let DQN solve LavaCrossing | 0 [0, 0.67] (authors'), 0 [0, 0.23] (ideal) |
| Coins speed PPO up, corridor M / L | 0.59 [0.14, 0.74] / 0.09 [0, 0.68] |
| Trap slows DQN, corridor S / M | 1.57 [1.19, 3.0] / 4.21 [1.14, 6.21] |
| Delayed vs dense, PPO, T = 5 / 10 / 20 | 1.19 [1.13, 1.31] / 1.34 [1.12, 1.59] / 1.76 [1.47, 2.25] |
| Delayed easier than sparse, PPO, T = 10 | 0.25 [0, 0.55] |

Not solid (the interval includes "no change"):

| Finding | Ratio [95% interval] |
|---|---|
| Authors' bonus slows PPO on DoorKey (c = 1) | 1.74 [0.80, 4.67] |
| Bonuses speed PPO up on LavaCrossing | 0.60 [0.24, 1.29] (authors'), 0.77 [0.28, 1.67] (ideal) |
| Trap as fast as Sparse for PPO, corridor S / M | 0.86 [0.55, 1.17] / 0.86 [0.21, 1.07] (consistent with "no slower") |

- The LavaCrossing result is uncertain mainly because PPO's *unshaped* baseline varies a lot between seeds: 132k [61k, 359k].
- **Scorecards:**
  - Claim 3 direction counts: H 7 [5, 8], EPW 5 [3, 8], 1/P 5 [3, 8] of 20. These overlap, so no predictor is clearly better.
  - Claim 4, rank correlation over the 18 main tasks: 1/P minus H = +0.76 [+0.59, +0.93] (PPO) and +0.84 [+0.72, +1.13] (DQN). On these tasks, 1/P beats H clearly, beyond seed noise.

## Claim 2: how many tasks would a clear answer need?

**Result: our 12-task test could not have given a clear answer, and even the paper needs all 155 tasks. On MiniGrid alone, H's lead over EPW is not significant even with all 33 tasks.**

- **Simulation on the paper's own numbers** (Table G.4). Draw N tasks at random, and count how often the game-clustered 95% interval of "H minus EPW" lies above 0:

  | Tasks drawn | 12 | 24 | 48 | 96 | all 155 |
  |---|---|---|---|---|---|
  | PPO (lead on all tasks +0.13) | 0% | 5% | 18% | 46% | above 0 |
  | DQN (lead on all tasks +0.16) | 2% | 7% | 18% | 45% | above 0 |

  MiniGrid only: lead +0.06 (PPO) and +0.08 (DQN); the interval includes 0 even with all 33 tasks.
- **Scaling our own interval** (width ~ 1/√N) gives about 18–21 tasks. That is optimistic: it assumes our observed lead (+0.15) is the true lead, while the paper's MiniGrid numbers suggest about half of that.
- **What this means:** "H beats EPW" is a small effect that needs the whole benchmark to show. On a subset like ours, "holds in direction, not significant" is the expected outcome even if the paper is right.
