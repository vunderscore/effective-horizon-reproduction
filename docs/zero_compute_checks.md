# Zero-compute checks: does Table 2 survive, and does Table 3a?

*2 Nov 2026. Script: `analysis/zero_compute_checks.py`; full output: `results/zero_compute_checks/output.txt` (about 4 min on 1 CPU, 2,000 bootstrap resamples, seed 0). Two sources of PPO/DQN numbers: the paper's Table G.4 and the BRIDGE dataset (`summary.csv`).*

## Key results

1. **"Effective horizon (EH) beats EPW" survives the evaluation stress tests, except for DQN on the dataset's numbers.**

   | Source | Algorithm | EH − EPW Spearman, resample MDPs | Resample whole games | After dropping 11 MDPs a random policy often solves |
   |---|---|---|---|---|
   | Paper | PPO | [+0.03, +0.23] | [+0.03, +0.24] | 0.76 vs 0.60, CI [+0.03, +0.33] |
   | Paper | DQN | [+0.04, +0.27] | [+0.01, +0.28] | 0.67 vs 0.47, CI [+0.03, +0.35] |
   | Dataset | PPO | [+0.05, +0.24] | [+0.03, +0.28] | 0.74 vs 0.56, CI [+0.03, +0.36] |
   | Dataset | DQN | **[−0.09, +0.12]** | **[−0.10, +0.13]** | **0.53 vs 0.52, CI [−0.14, +0.16]** |

   - Clustering by game (65 games; Breakout and Freeway each appear 8 times) barely widens the CIs.
   - Controlling for horizon T and number of actions A changes nothing (partial Spearman EH 0.81 vs EPW 0.69 on paper PPO).
   - Removing MDPs that a random policy already solves makes EH's lead *larger* in three of four cases (paper PPO: 0.12 → 0.16), not smaller.

2. **Simple features are weak, except one.** T, A, S and T² alone have Spearman 0.1–0.3. But **1 / P(a random episode gets the optimal return)**, which needs no planning theory, comes close to the EH bound:

   | Source | PPO rho / AUROC: EH | 1/P(random optimal) | DQN rho / AUROC: EH | 1/P(random optimal) |
   |---|---|---|---|---|
   | Paper | 0.81 / 0.92 | 0.69 / 0.89 | 0.74 / 0.92 | 0.59 / 0.90 |
   | Dataset | 0.79 / 0.93 | 0.68 / 0.88 | 0.65 / 0.84 | 0.52 / 0.82 |

   The game-clustered CI of the Spearman difference touches 0 in three of four cases (e.g. dataset PPO [−0.00, +0.23]); the AUROC difference includes 0 in all four. So EH is ahead, but by less than its lead over EPW suggests. This is an *interpretation* of EH (for goal MDPs, Theorem B.4 bounds H by exactly this probability), not a refutation.

3. **Per benchmark, EH's advantage over EPW comes mostly from Atari** (paper PPO: 0.73 vs 0.43). On Procgen, EPW and even 1/P(random optimal) match or beat EH (paper DQN: EH 0.81, EPW 0.87, 1/P 0.88). On MiniGrid all three are close (0.78–0.91).

4. **Table 3a (reward shaping) does not reproduce cleanly from the dataset.**

   | Algorithm | n (solved both) | EH Spearman | EPW Spearman | Median ratio: EH / EPW / no change | Paper (EH / EPW / no change) |
   |---|---|---|---|---|---|
   | PPO | 39 | **0.60** [0.35, 0.79] | −0.04 [−0.37, 0.33] | 2.95 / 5.49 / **2.40** | 0.48, 0.20; 2.4 / 2.1 / 1.3 |
   | DQN | 26 | 0.20 [−0.19, 0.58] | **0.48** [0.01, 0.78] | 2.16 / 1.90 / **1.53** | 0.35, 0.70; 12 / 12 / 1.9 |

   (CIs resample base MDPs, since several shaped versions share one base MDP.)
   - **PPO:** the paper's claim holds and is even stronger on the dataset's numbers. EH ranks the shaping effect clearly better than EPW.
   - **DQN:** EH does not beat EPW, and gets the direction (faster vs slower) right only 50% of the time.
   - **Both:** predicting "shaping changes nothing" has the lowest median ratio, as in the paper.
   - **The paper's filter** (keep only MDPs solved with and without shaping) drops 13 MDPs that shaping rescues for PPO and 8 for DQN, plus 4 and 6 it breaks. Claim 3 should include these as censored points.

## What this means for the claims

- **Claim 2 (robustness of Table 2):** the evaluation side (2b) mostly confirms the paper for PPO; the open question remains DQN, which is exactly where the measurement disagreement sits. This makes the measurement reruns (2a) the deciding experiment.
- **New angle for the report:** "1/P(random episode optimal)" is a strong, simple baseline that the paper never reports.
- **Claim 3 (shaping):** partly confirmed (PPO yes, DQN no) before any training. The dose-response runs should focus on whether the DQN failure is real or a measurement artefact.

## Caveats

- 1/P(random optimal) is computed from the tabular MDP (`reward_optimal_probability` in `summary.csv`), so it is not free in practice either; it is just much simpler than H.
- Spearman uses only solved MDPs, so it is a selection on the outcome, as in the paper.
- MiniGrid clusters are environment families (Empty, DoorKey, …), which is a choice; Atari and Procgen clusters are games.
