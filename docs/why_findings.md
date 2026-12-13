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
- The paper's text rule (R6) is reached through its training-episode half (R2) in every PPO run and in 76 of 120 DQN runs. The aggregated numbers differ by less than 0.5%.
- The released code's full rule (R8) gives the same aggregated numbers as its median half (R3) for every task. In 44 DQN runs the 10k-step greedy check fires first.
- The paper's tables match R8 (1.00×), not R6 (0.7–0.9×). See `docs/claim1_2_reruns.md`.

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
  - Test: train DQN for 600k steps with the 500k ε schedule, then record its actions (`analysis/dqn_shaping_trace.py` → `results/shaping_why/trace_*.txt`).

**What the trace shows (13 Nov):**

| Run | Greedy behaviour (10 episodes) |
|---|---|
| No shaping (c = 0), seed 0 | picks up key, opens door, reaches goal in 14 steps, every episode |
| c = 1, seed 0 | picks up the key (+0.2), then presses "toggle" 96 times in place; never opens the door |
| c = 1, seed 1 | presses "pickup" 100 times from the start, without walking to the key; return 0 |

- With ε = 0.05 noise, the shaped agents also drop and re-pick the key now and then (12 drops in 10 episodes). That is some support for the "hidden flag" idea, but it is not the main pattern.
- **The main pattern is a collapse onto the bonus-paying actions:** "pickup" and "toggle" are the two actions that sometimes pay +0.2. The network learns that these actions are worth something and over-applies them in states where they do nothing.
  - In those states, pressing them is a no-op: the agent stays where it is, sees the same picture, and keeps choosing the same action.
  - Its ε of 0.01 is then too small to escape, so it never reaches the door or the goal again.
  - Tabular Q-learning cannot do this, because it has no generalisation between states.
- **Working explanation:** the bonuses give DQN an easy, generalisable signal ("pickup/toggle are good"). Function approximation spreads it to every state, and the no-op self-loop locks it in. The goal reward (+1) is further away and rarer, so it never wins.
  - This is a property of DQN with function approximation and ε-greedy exploration, not of the shaped MDP. A random-rollout measure like H cannot see it by construction.
- **Q-value check (13 Nov).** We read DQN's own value estimates (Q) at the first 5 steps and compared them with the discounted return the agent actually got from there:

  | Run | DQN's Q-values (6 actions) | Spread between actions | Return actually obtained |
  |---|---|---|---|
  | c = 0, seed 0 | 0.86–0.91 | ≈ 0.02 | 0.88–0.91 (estimates are accurate) |
  | c = 1, seed 0 | 0.61–0.63 | ≈ 0.01 | 0.19–0.20 (≈ 3× too high) |
  | c = 1, seed 1 | 0.93–0.95 | ≈ 0.02 | 0.00 (pure over-estimate) |

  - Without shaping, DQN's values are accurate.
  - With shaping, they are **inflated and almost flat across actions**. Every action looks about equally good, so the greedy choice comes down to tiny differences, and a do-nothing action can win.
  - Once the agent stands still, every transition it sees says "my value now = 0.99 × my value next step". The 100-step limit is treated as a time-out, so these transitions are bootstrapped, not ended. Nothing ever corrects the inflated value. The values are kept up by bootstrapping, and by generalisation from the states where bonuses are really paid.
- **Where this leaves the explanation:**
  - *Confirmed:* DQN's failure comes with inflated, flat Q-values and a self-loop on bonus-related actions, and tabular Q-learning does not fail.
  - *Not yet tested:* why the bonus triggers this. Our guess is that the early, easy bonus reward shapes the network before any goal is found, and then the goal signal is too rare to separate the actions again.
  - *Tested next (13 Nov):* the two usual fixes. See "Two standard DQN fixes do not help" below.
### Two standard DQN fixes do not help (13 Nov)

**Result: neither fix gets DQN to the goal. Each lowers the over-estimate somewhat, but the Q-values stay flat and the agent still loops on the spot.**

Setup: DoorKey-6x6 with the authors' bonus (c = 1), 600k steps, ε decay over 500k, 3 seeds per variant, then 10 greedy episodes. Script: `analysis/dqn_shaping_mechanism.py` → `results/shaping_why/mechanism_<variant>_seed<s>.txt`.

- **Time-out as a real ending** (`handle_timeout_termination=False`): the 100-step limit counts as the end of the episode, so a do-nothing loop can no longer keep its value up by bootstrapping forever. *Why test it:* it is the cause the Q-value check suggested.
- **Double DQN:** the online network picks the next action and the target network scores it. This is the standard fix for over-estimation (van Hasselt et al. 2016). *Why test it:* the Q-values were inflated.

| Variant | Goal reached (greedy, 3 seeds × 10 episodes) | Q(start), best action | Return actually obtained | What the agent does |
|---|---|---|---|---|
| Unchanged DQN | 0 / 30 | 0.63, 0.95, 1.00 | 0.19, 0, 0 | toggle ×96 after key; pickup ×100; forward ×99 into a wall |
| Time-out as ending | 0 / 30 | 0.37, 0.33, 0.48 | 0, 0.20, 0 | toggle ×100; pickup/drop key ×50; pickup ×100 |
| Double DQN | 0 / 30 | 0.40, 0.41, 0.66 | 0.20, 0.20, 0.20 | pickup/drop key ×50 (2 seeds); pickup ×95 |

What it shows:
- **Over-estimation goes down but does not go away.** The best Q(start) drops from 0.86 on average to 0.39 (time-out) or 0.49 (Double DQN), against a real 0–0.2. The spread between actions stays about 0.01–0.03, so the values stay flat.
- **The policy does not get better.** With both fixes, the agents settle on "pick up the key, then drop it and pick it up again". That earns exactly the first pickup bonus (0.2 × 0.99 = 0.198). Re-picking pays nothing, because the authors' bonus is paid only the first time. Going on to the door and the goal would be worth about 1.2.
- So the agents are stuck in a **local optimum worth 0.2**, not chasing a reward loop that the bonus pays for.

What this rules out, and what is left:
- **Ruled out as the main cause:** bootstrapping through time-outs, and over-estimation in the target. Both make the numbers worse, but removing them does not fix the behaviour.
- **Left:** the network cannot tell the actions apart (flat Q). Once the early, easy bonus is learned, the agent's greedy behaviour circles around the key. Goal transitions then become rare in the replay buffer, and the small goal signal never separates the actions again. Tabular Q-learning, with the same ε schedule, does not have this problem, because it stores each state's values separately.
- **Possible further test (not run):** add the hidden "key already picked up" flag to the observation, or use a larger network or lower learning rate. We consider this optional: for Claim 3 it is enough to know that the failure comes from DQN's learning, not from the MDP.

### Which bonuses make DQN stuck? (15 Nov, from the shaping-kind runs)

**Result: not every bonus does it. DQN solves DoorKey with the ideal potential-based bonus (10/10 seeds, 200k steps, slightly faster than without shaping) and with the straight-line one (344k). It fails with the authors' bonus (0/10) and with the noisy potential (0/10).**

- The two bonuses that break DQN both have **local bumps**. The authors' bonus pays only at the key and the door. The noisy potential's noise (sd 0.1) is larger than the ideal potential's rise per step (≈ 0.03).
- The two that work rise smoothly towards the goal (or towards a wrong but fixed target, for the straight-line one).
- This fits the mechanism above: DQN settles on a local optimum next to a bump and its flat Q-values cannot pull it away. Tabular Q-learning, which keeps each state's values separate, is not trapped.
- Status: a hypothesis that fits 4 bonus types on one game. A direct test would be the ideal potential plus bumps of a controlled size.
- Source: `analysis/shaping_kinds_runs.py` → `results/shaping_kinds/runs.txt`.

- **What this means for Claim 3:** H cannot predict this failure by construction. H describes how hard the *MDP* is for an algorithm that plans with random rollouts, and the shaped MDP is not harder (tabular Q-learning gets faster). DQN's failure is a property of DQN's learning dynamics with function approximation. This is a candidate reason why, in the dataset, H predicts shaping effects for PPO but not for DQN (our PPO runs will tell). It is also a limit of what any measure computed from the MDP alone can predict.


## Claim 3 (theory side): why does H barely move when the bonus is scaled?

**First attempt, inconclusive** (`analysis/shaping_gap_profile.py` → `results/shaping_why/gap_profile.txt`).

- **What we did:** along the path GORP would take with unlimited rollouts, we measured how clearly the best action stands out from the runner-up, relative to the noise of one random rollout (signal-to-noise).
- **What it shows:**
  - The bonus is *not* just a constant offset: it changes some actions' random Q-values more than others.
  - The weakest step's signal-to-noise moves in the same direction as H for c = 0.5 (worse than no shaping) but not for c = 2.
- **Why this is not the full answer:** with a 100-step limit and short optimal paths, GORP can pick a wrong action and still recover. So H is not set by a single weakest step on one path. It is set by the failure probability summed over all states GORP may wander into.
- **Proper test (planned):** extend our exact H computation (Claim 4) to non-0/1 rewards with a normal approximation for the rollout means. Then compute H for the shaped MDPs ourselves and see *which states* contribute most of GORP's failure probability, with and without shaping.

### Bumps sweep (predictions written 19 Nov 2026, before the runs)

Test of the "bumps" hypothesis above: DoorKey-6x6 with the ideal potential plus the same noise pattern at sd 0.01, 0.03 and 0.05 (the existing runs cover 0 and 0.1). Built by `analysis/build_shaping_kinds.py` (`pbrs_noisy001/003/005`). The bonus reaches training exactly as in the tables (`results/shaping_kinds/wrapper_check.txt`, all OK). DQN only, 2 settings × 5 seeds, 30 runs, via `run_rerun_set.py --extra`.

| Noise sd | 0 (ideal) | 0.01 | 0.03 | 0.05 | 0.1 (noisy) |
|---|---|---|---|---|---|
| Typical bump between neighbouring positions (sd × √2) | 0 | 0.014 | 0.042 | 0.071 | 0.14 |
| Compared with the true per-step rise (0.029) | none | smaller | larger | larger | much larger |
| DQN, already measured | 200k, 10/10 solved | ? | ? | ? | not by 2M, 0/10 |

Theory for these versions (authors' Julia code, k = 1, horizon 100; computed before the runs):

| Noise sd | 0 (ideal) | 0.01 | 0.03 | 0.05 | 0.1 (noisy) |
|---|---|---|---|---|---|
| H | 3.79 | ∞ | ∞ | ∞ | ∞ |
| EPW | 1 | 1 | 8 | 12 | 12 |

Predictions:
- **Our hypothesis:** DQN keeps solving the task while the bumps are smaller than the per-step rise (sd 0.01). It starts failing somewhere between sd 0.01 and 0.03, where the bumps become larger than the signal. If instead DQN fails already at 0.01, or still succeeds at 0.05, the "bumps" explanation is wrong or incomplete.
- **H:** impossible for every bump size, even 0.01. Random-rollout estimates are noisy enough that tiny bumps already flip GORP's choices.
- **EPW:** easy at 0.01 (EPW 1, as for the ideal bonus), harder at 0.03 and 0.05.

### Bumps sweep: results (20 Nov 2026)

**Result: the "bumps" explanation holds in shape. DQN gets steadily worse as the bumps grow, but tolerates more than we predicted: no effect at 0.01, slower at 0.03, failing from 0.05. H calls every bump size impossible, so it is wrong at 0.01 and 0.03; EPW (1 → 8 → 12) follows DQN's slide.**

| Noise sd (typical bump) | 0 | 0.01 (0.014) | 0.03 (0.042) | 0.05 (0.071) | 0.1 (0.14) |
|---|---|---|---|---|---|
| DQN steps [95% seed interval] | 200k [168k, 219k] | 201k [185k, 221k] | 280k [272k, 351k] | 1.92M [773k, not by 2M] | not by 2M |
| Seeds unsolved | 0/10 | 0/10 | 0/10 | 4/10 | 10/10 |
| Ratio to no bumps | 1 | 1.01 [0.89, 1.25] | 1.40 [1.28, 1.76] | 9.6 [3.9, ∞] | ∞ |
| H / EPW | 3.79 / 1 | ∞ / 1 | ∞ / 8 | ∞ / 12 | ∞ / 12 |

- Prediction check: "solves at 0.01" ✓. "Starts failing between 0.01 and 0.03" ✗: at 0.03 DQN is only 1.4× slower. Failure starts between 0.03 and 0.05, i.e. once the bumps are about 1.5–2.5× the true per-step rise (0.029), not as soon as they exceed it.
- So DQN tolerates some bumpiness, slows down, then breaks. This fits "DQN gets trapped next to bumps" and gives it a size: roughly twice the real signal.
- Script: `analysis/optional_tests.py` → `results/optional_tests/output.txt`.
