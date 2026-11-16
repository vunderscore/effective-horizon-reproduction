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
