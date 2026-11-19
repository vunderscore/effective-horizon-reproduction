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
- 180 runs on the shuffled toys are running on the laptop (about 27 CPU-hours). The original-toy runs are kept as evidence of the shortcut (`results/custom_envs/runs.txt`, last section).
