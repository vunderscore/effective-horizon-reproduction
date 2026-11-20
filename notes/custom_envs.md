# Claim 4: H on tasks we built ourselves

*16 Nov 2026. Design, checks and predictions, all written before any training run. Results go below once the runs are in.*

## Why

On BRIDGE's MiniGrid tasks, H and "how often a random player wins" (1/P) are almost the same number (rank correlation 0.99, `notes/why_findings.md`). So our reruns cannot show whether H adds anything beyond 1/P. Here we build tasks where H, EPW and 1/P **disagree**, train PPO and DQN on them, and see which predictor the training follows.

## The 18 tasks

Code: `scripts/custom_envs.py`. Pictures: `report/figures/corridor_<size>_<reward>.png`.

**Corridor tasks (9).** MiniGrid, with the same wrappers, observations, 6 actions and 100-step limit as BRIDGE. Three one-cell-wide corridor layouts, S, M and L (shortest path 7, 16 and 27 actions), each with three reward types:

| Reward type | What it pays | Why it is interesting |
|---|---|---|
| Sparse | +1 at the goal | Baseline |
| Coins | +1 at the goal, +0.1 per coin on every corridor cell (a coin disappears once collected) | Every goal-reaching game collects every coin, so 1/P is **identical** to Sparse, but rewards now come at almost every step |
| Trap | +1 at the goal; a decoy two cells *behind* the start ends the game with +0.5 | A random player hits the decoy in 46% of games. Random-play estimates point to the decoy |

The layout is the same for all three reward types; only the rewards differ. Coins and decoys are coloured floor tiles, because the authors' state save/restore only rebuilds standard MiniGrid objects. The coin and decoy rewards are added outside the authors' wrappers (their wrapper turns any positive reward into 1), the same way their own shaping bonuses are added.

**Figure 2 toy tasks (9).** From the paper's Figure 2 (`analysis/figure2_synthetic.py`): a path of T steps with 4 actions and one correct action per step. Sparse (+1 only for completing the path), Dense (+1 for every correct action), Delayed (the count of correct actions paid at the last step). T = 5, 10, 20. They are played straight from their tables, and the observation is a one-hot code of the state. **All three kinds have the same 1/P**, but H and EPW disagree on Delayed. The paper computes H for these tasks but never trains PPO or DQN on them.

## Checks

- **Tables match the games** (`analysis/check_custom_envs.py` → `results/custom_envs/check.txt`). The exact tables were built with the authors' `construct_mdp.jl`. In 2,000 random games per corridor task, every step's reward and episode end agrees with the table. All OK.
- **Rewards are what we intended.** A scripted shortest path earns 1.0 (Sparse), 2.3 (Coins, M) and 1.0 (Trap), and walking into the decoy earns 0.5.
- **Training works** on both kinds of task (smoke runs). PPO solves Delayed T = 10 in about 26k steps.

## Predictions (written before training)

Theory: authors' Julia code, k = 1, exactly as for BRIDGE (`analysis/custom_theory.py` → `results/custom_envs/theory.txt`, `data/custom_mdps/summary.csv`). Predicted steps = T²A^H for H, T²A^EPW for EPW, and 1/P.

| Task | 1/P | EPW | H | Predicted steps by H |
|---|---|---|---|---|
| Corridor S: Sparse / Coins / Trap | 9 / 9 / 9 | 7 / 5 / 7 | 2.29 / 2.86 / **∞** | 6e5 / 1.7e6 / never |
| Corridor M: Sparse / Coins / Trap | 2.0e3 / 2.0e3 / 2.0e3 | 16 / 10 / 16 | 4.88 / 3.39 / **∞** | 6.2e7 / 4.4e6 / never |
| Corridor L: Sparse / Coins / Trap | 2.6e7 / 2.6e7 / 2.6e7 | 27 / 21 / 27 | 11.40 / 3.48 / **∞** | 7.4e12 / 5.1e6 / never |
| Toy T = 5: Sparse / Dense / Delayed | 1.0e3 (all) | 5 / 1 / 5 | 4.79 / 2.16 / 2.16 | 1.9e4 / 500 / 500 |
| Toy T = 10: Sparse / Dense / Delayed | 1.0e6 (all) | 10 / 1 / 10 | 9.79 / 2.85 / 2.85 | 7.9e7 / 5.2e3 / 5.2e3 |
| Toy T = 20: Sparse / Dense / Delayed | 1.1e12 (all) | 20 / 1 / 20 | 20.5 / 3.60 / 3.60 | 8.9e14 / 5.9e4 / 5.9e4 |

What each predictor says, in plain words:

| Comparison | H says | EPW says | 1/P says |
|---|---|---|---|
| Coins vs Sparse | Much easier on M and L (14× and 10⁶×); slightly *harder* on S (2.8×) | Easier | Same |
| Trap vs Sparse | Impossible (H = ∞, k_min 2, 14, 25) | Same | Same |
| Delayed vs Dense | Same | Much harder (EPW = T instead of 1) | Same |
| Delayed vs Sparse | Much easier | Same | Same |

So:
- If PPO/DQN solve Trap about as easily as Sparse, H is wrong there and 1/P is right.
- If they solve Coins much faster than Sparse on M and L, H is right and 1/P is wrong.
- If they solve Delayed as fast as Dense, H is right and EPW is wrong. That's the paper's own main argument (Section 5.1), tested for the first time with real training.

Analysis script, also written before the runs: `analysis/custom_runs.py` (Table 2 metrics over the 18 tasks, plus the planned comparisons above, with the ±25% "same" band as in Claim 3).

## Runs

360 runs: 18 tasks × PPO/DQN × 2 settings × 5 seeds, cap 2M, rule R3. Command: `python scripts\run_rerun_set.py --custom --jobs 10` (writes to `results/custom`).

## Results, part 1: corridor tasks (19 Nov 2026)

**Result: on the corridor tasks, H's "impossible" for the Trap is wrong, and the simple measures rank the tasks better than H does. H is right that coins help on the larger corridors, where the random-player count wrongly says "no change".**

Steps to solve (rule R3, median of 5 seeds, best of 2 settings; "not by 2M" = median seed unsolved within 2M steps). Script: `analysis/custom_runs.py` → `results/custom_envs/runs.txt`.

| Corridor | H: Sparse / Coins / Trap | PPO: Sparse / Coins / Trap | DQN: Sparse / Coins / Trap |
|---|---|---|---|
| S (7 moves) | 2.29 / 2.86 / ∞ | 19k / 17k / 16k | 78k / 83k / 123k |
| M (16 moves) | 4.88 / 3.39 / ∞ | 62k / 37k / 53k | 242k / 211k / 1.02M |
| L (27 moves) | 11.40 / 3.48 / ∞ | 1.08M / 98k / not by 2M | not by 2M / 340k / not by 2M |

- **Coins (H right, 1/P wrong).** On the large corridor, coins make PPO 11× faster and turn DQN from failing into solving (340k). On M, PPO is 1.7× faster. A random player wins exactly as often as without coins, so 1/P predicted no change. H predicted the speed-up. On S, H predicted a small slow-down, and nothing changed.
- **Trap (H wrong on S and M).** H says the trap makes the task impossible. PPO solves it as fast as Sparse on S and M. DQN solves it too, 1.6× and 4.2× slower. Only on L do both fail, where even Sparse is barely solved. This is the same pattern as LavaCrossing in Claim 3: H is built on random play, a random player walks into the decoy half the time, so H is fooled. PPO and DQN learn from their own improving play and soon find that the goal (+1) beats the decoy (+0.5).
- **Ranking all 9 corridor tasks** (rank correlation over solved tasks): PPO H +0.19, EPW +0.95, 1/P +0.87; DQN H +0.68, EPW +0.87, 1/P +0.95. H ranks worst, mainly because of its ∞ for the Trap.

## The toy tasks had a shortcut (found 19 Nov 2026)

**In the Figure 2 toys as built, the correct action is action 0 at every step. A neural network can learn "press 0" once for all states, so these toys did not test exploration.**

- Evidence: on sparse T = 20, where a random player wins once in 10¹² games, PPO's greedy policy walked the whole path after 9k steps. Its training had not yet seen a single reward (first rewarded episode at 210k–546k steps).
- The theory cannot see this: H, EPW and 1/P do not change when actions are relabelled. Like H's blindness to DQN's learning problems in Claim 3, this is something about the *learner* (here: generalisation across states through the shared output layer) that no number computed from the task alone can capture.
- **Fix:** the same toys with the action labels shuffled in every state (`analysis/build_toy_shuffled.py`; the same correct-action sequence for sparse, dense and delayed). The authors' Julia code gives identical k_min, EPW and H for all 9 (`results/custom_envs/toy_shuffled_build.txt`). Quick check: PPO's greedy policy no longer solves sparse T = 20 within 60k steps. Dense T = 10 is still learned (55k steps, against 19k with the shortcut).
- **Also seen:** on the toys, DQN's R3 number is set by its exploration schedule, not by learning. It is about 392k, 450k and 481k for T = 5, 10, 20 whatever the reward. R3 needs the median training episode to be optimal, which with ε-greedy noise on 20 steps only happens once ε has almost fully decayed. We will report the greedy-evaluation rule (R1) next to R3 for the toys.
- 180 runs on the shuffled toys (done 19 Nov, below). The original-toy runs are kept as evidence of the shortcut (`results/custom_envs/runs.txt`, last section).

## Results, part 2: the shuffled toy tasks (19 Nov 2026)

**Result: the paper's Figure 2 argument holds in real training. With delayed rewards PPO is only 1.2–1.8× slower than with dense rewards. H predicted "no change"; EPW predicted 256× to 10¹¹× slower. H is also right that delayed is much easier than sparse, which EPW and the random-player count miss. But H overstates every effect by orders of magnitude.**

PPO, steps to solve (rule R3; "not by 2M" = median seed unsolved):

| Path length T | Sparse | Dense | Delayed |
|---|---|---|---|
| 5 | 28k | 22k | 26k |
| 10 | 298k | 55k | 74k |
| 20 | not by 2M | 142k | 249k |

Size of each effect (ratio of steps), predicted vs measured for PPO:

| Comparison | H predicts | EPW predicts | 1/P predicts | PPO measured |
|---|---|---|---|---|
| Delayed / Dense, T = 10 | 1 | 2.6 × 10⁵ | 1 | 1.34 |
| Delayed / Dense, T = 20 | 1 | 2.8 × 10¹¹ | 1 | 1.76 |
| Delayed / Sparse, T = 10 | 7 × 10⁻⁵ | 1 | 1 | 0.25 |
| Delayed / Sparse, T = 20 | 7 × 10⁻¹¹ | 1 | 1 | 0 (sparse unsolved) |
| Coins / Sparse, corridor L | 7 × 10⁻⁷ | 2 × 10⁻⁵ | 1 | 0.09 |

- **H's central argument against EPW holds.** EPW looks at how far ahead you must plan with *exact* values, so paying the reward at the end looks very hard to it. H looks at *random rollouts*, which still see that the correct moves add up to a higher final payout. PPO behaves like H says, only somewhat slower.
- **H gets the direction right where the random-player count cannot.** A random player wins sparse, dense and delayed equally rarely (once in 10¹² games at T = 20), but PPO solves dense and delayed and fails at sparse.
- **H overstates sizes.** It predicts differences of 10⁴ to 10¹⁰; PPO shows 4–11×. Its predicted step counts are upper bounds (Theorem 5.4), so this is not a contradiction, but it means H ranks tasks better than it sizes the gaps.
- **DQN does something no predictor expects.** With the fast exploration schedule, 3 of 5 seeds solve sparse T = 20, where a random player wins once in 10¹² games. All of their first successes come at 400k–670k steps, when ε has almost fully decayed. With slow decay (ε stays high, so play stays random), 0 of 5 succeed in 100,000 episodes. Our reading: once play is mostly greedy, DQN's value estimates for actions it has tried and found worthless fall, while untried actions keep their starting values. So the greedy policy tries new actions in turn, a directed search rather than random play. All three predictors assume random exploration, so none can see this.
- **DQN's R3 numbers on the toys are set by its exploration schedule** (about 389k, 449k and 481k for T = 5, 10, 20 whenever the task is learned), as noted above.

## Claim 4 verdict (19 Nov 2026)

**Partly supported. H wins exactly where the paper says it should: delayed rewards against EPW, and frequent rewards (coins) against the random-player count. It fails where random play is misleading: its "impossible" for the Trap is wrong for PPO on 2 of 3 sizes. And no predictor sees what the learner itself adds (a shared action preference, DQN's directed search).**

| | H | EPW | 1/P |
|---|---|---|---|
| Rank correlation over the 18 main tasks, PPO / DQN | +0.16 / −0.05 | +0.36 / +0.01 | **+0.92 / +0.80** |
| Planned comparisons, direction right (of 12), PPO / DQN | 6 / 3 | 7 / 5 | 5 / 7 |

- Over all 18 tasks, the plain random-player count ranks difficulty best. H ranks worst, mainly because it calls the three Trap tasks impossible, and PPO solves two of them as fast as Sparse.
- The direction counts are close, and each predictor wins different comparisons. That is the point of the test: each one captures something different.
- Full output: `results/custom_envs/runs.txt`. The effect-size table was added after the runs. Everything else was fixed in advance.

## Optional test: how far away must the decoy be? (predictions written 19 Nov 2026, before the runs)

Why: in the main runs, H calls every Trap task impossible, yet PPO solves the small and medium traps as fast as Sparse, and DQN is only slowed (1.6× and 4.2×). Does the decoy's effect depend on how often play stumbles into it? Is there a distance where H's "impossible" starts to hold, or does it never hold?

Tasks: corridor M with the decoy 5 or 8 cells behind the start (instead of 2), each with a Sparse twin on the same layout (`scripts/custom_envs.py`, `trap_distance_layout`). The goal path is identical in all of them. Tables were built with the authors' code; theory in `results/custom_envs/theory.txt`. Random play: `analysis/trap_distance_random.py` → `results/custom_envs/trap_distance_random.txt`.

| Decoy distance | Random player reaches the decoy | Random player reaches the goal (Trap / Sparse) | H (Trap / Sparse) | k_min (Trap) |
|---|---|---|---|---|
| 2 (main runs) | 46% | 0.04% / 0.07% | ∞ / 4.88 | 14 |
| 5 | 15% | 0.03% / 0.07% | ∞ / 4.88 | 14 |
| 8 | 3% | 0.07% / 0.06% | ∞ / 4.88 | 14 |

Predictions:
- **H:** Trap is impossible at every distance (unchanged ∞).
- **1/P:** no difference between Trap and Sparse at any distance.
- **Our hypothesis** (from the main runs): the decoy slows learners by attracting play early on, so its effect should shrink as the decoy gets harder to stumble into. DQN's slowdown (4.2× at distance 2) should fall towards 1× at distance 8. PPO should stay about as fast as Sparse throughout.

40 runs per distance (Trap + Sparse, PPO + DQN, 2 settings × 5 seeds), 80 in total, via `run_rerun_set.py --extra`.

## Optional test, trap distance: results (20 Nov 2026)

**Result: our prediction was wrong for DQN. The decoy slows DQN about 4× even when it sits 8 cells away, where random play reaches it in only 3% of games. PPO is never slowed by the decoy, at any distance. H's "impossible" is wrong at every distance.**

Trap ÷ Sparse steps on the same layout [95% seed interval] (`analysis/optional_tests.py` → `results/optional_tests/output.txt`):

| Decoy distance (random play hits it) | 2 (46%) | 5 (15%) | 8 (3%) |
|---|---|---|---|
| PPO | 0.86 [0.21, 1.07] | 0.17 [0.04, 0.93] | 0.50 [0, 3.0] |
| DQN | 4.2 [1.1, 6.2] | 1.6 [0.7, 4.8] | 4.3 [1.4, ∞] |
| H (Trap / Sparse) | ∞ / 4.88 | ∞ / 4.88 | ∞ / 4.88 |

- **DQN:** the effect does not fade with distance, so it is not about stumbling into the decoy by chance. Once DQN has found the +0.5, it keeps going back: the same "settles for the first decent reward" behaviour as on shaped DoorKey (Claim 3).
- **PPO:** never slower with the decoy. At distance 5 it is even clearly faster: Trap 45k with 0/10 seeds unsolved, against Sparse 262k with 3/10 unsolved. A possible reason (not tested): with a long dead end, Sparse games can waste many steps wandering into it, while in Trap the decoy ends those games early.
- **H:** wrong everywhere. Both algorithms solve every trap at the median.
