# The "why" behind our results (running note)

*Started 12 Nov 2026. One section per question; each says what we found, how we know, and what is still open. Scripts and outputs are named in each section.*

## Claim 2: why does "how often a random player wins" predict as well as H?

**Answer: on MiniGrid the two are almost the same number. They only come apart on Atari and Procgen.**

- Across all 155 dataset MDPs, the rank correlation between the effective-horizon bound and 1/P(random episode optimal) is 0.79.
- Within MiniGrid it is **0.99**. So on our 12 rerun MDPs, both predictors rank the games almost identically, and they must tie.
- **Why they match on MiniGrid:** the reward is 1 for reaching the goal and 0 otherwise, so the random policy's Q-values (which GORP uses) are exactly "probability that random play from here reaches the goal". H is computed from the gaps between these probabilities, and those gaps scale with how often random play wins overall.
- **Where they disagree, and why:**
  - **Freeway:** random play almost never gets the optimal score (P around 10⁻¹¹ to 10⁻²⁵), but H is moderate (≈ 8). Rewards are frequent, so acting greedily on short random rollouts works even though a fully random game is hopeless. This is Figure 2b's "dense rewards" case.
  - **Pong-30, Bowling-30:** random play is optimal fairly often (P ≈ 10⁻³ to 10⁻²), but H is large (15–19), because these MDPs need to look several steps ahead (k_min = 2–6).
- **What this means for Claim 2:** the paper's evidence that H beats this simple baseline must come from Atari and Procgen. MiniGrid cannot separate them. More MiniGrid runs therefore will not help with this question; a few Atari or Procgen MDPs would.
- Script: `analysis/why_random_baseline.py` → `results/why_random_baseline/output.txt`.

## Claim 1/2: why do the success rules disagree on easy MDPs?

(To do: show the R3 "100 episodes" floor and the greedy-evaluation lag directly from episode counts.)

So far:
- The paper's text rule (R6) is always reached through its training-episode half (R2).
- The released code's full rule (R8) is always reached through its median half (R3).
- The paper's tables match R8 (1.00×), not R6 (0.7–0.9×). See `notes/reruns_table2.md`.

## Claim 3: why does DQN get stuck on shaped DoorKey?

**What DQN does** (`analysis/shaping_dqn_behaviour.py` → `results/shaping_why/dqn_behaviour.txt`):

- With any positive bonus, DQN learns to collect a bonus (picking up the key) in almost every episode within 200k steps. It **almost never reaches the goal**: 2–30 goal episodes in 2M steps, against thousands without shaping.
- It does reach the goal by chance early on, at about the same time as without shaping. For example, with seed 0 the first goal comes after 33k steps without shaping and after 33–37k steps with it. But those successes never snowball into a learned behaviour.

**One cause ruled out** (`analysis/shaping_optimal_policy_check.py`): the shaped task still rewards going to the goal. Its exact optimal policy, with γ = 1 or γ = 0.99, reaches the goal at every strength. So this is a learning failure, not a changed task.

**The authors' door/key shaping is exactly potential-based for γ = 1**: we recovered a potential Φ with zero inconsistencies (`analysis/tabular_q_shaping.py`). It is not potential-based for γ = 0.99, and it is not reset to 0 at the end of an episode.

**Tabular Q-learning does *not* get stuck. Shaping helps it, as intended** (`analysis/tabular_q_shaping.py` → `results/shaping_why/tabular_q.txt`). Setup: same ε schedules as DQN, γ = 0.99, exact tabular MDPs, 2M steps, 5 seeds.

| DoorKey-6x6, ε decay 500k | c = −1 | c = 0 | c = 0.5 | c = 1 | c = 2 |
|---|---|---|---|---|---|
| Tabular Q: steps until the greedy policy reaches the goal (median) | never (0/5) | 373k | 60k | 60k | 60k |
| DQN: training rule R3 (median) | not by 2M | 240k | not by 2M | not by 2M | not by 2M |

- So **the bonus itself is not misleading**. With exact state information, it speeds learning up about 6×.
- Reversed shaping (c = −1) is harder for tabular Q-learning only with fast ε decay, where it is never solved. With slow decay it takes about as long as no shaping (509k vs 527k steps). This only partly matches H = ∞.
- **A properly potential-based version** (γ = 0.99, Φ = 0 at the end) changes almost nothing for tabular Q-learning on DoorKey (68k vs 60k). So the γ = 1 vs γ = 0.99 mismatch and the missing end-of-episode reset are **not** the cause either.
- On LavaCrossing the authors' shaping also helps tabular Q-learning (19k vs 52k steps), the same direction as DQN.
- **Remaining explanation: something DQN-specific.** Tabular Q-learning sees exactly which state it is in, including the hidden "key has already been picked up" flag. DQN sees only the grid picture, which does not show that flag.
  - Hypothesis: after dropping the key, the scene looks like a fresh key, so DQN keeps expecting a pickup bonus that never comes. It may then learn to fiddle with the key instead of going on.
  - Test running now: train DQN for 600k steps and record its actions (`analysis/dqn_shaping_trace.py`).
