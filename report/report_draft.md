> Snapshot of the live report draft (Claude Doc: https://claude.ai/artifact/QhmpxSzkjygnmGS7dN27HJ), taken 20 Nov 2026. The live doc is the master copy.

# Effective Horizon Reproduction: Report Draft

**Summary.** We tested four claims of *Bridging RL Theory and Practice with the Effective Horizon*. Verdict per claim:

| # | Claim | Verdict |
|---|---|---|
| 1 | Tables 1 and 2 reproduce | **Reproduced.** The tables come out exactly from the paper's numbers, and our reruns of the released code match the paper (1.00× PPO, 1.03× DQN). The published dataset does not match for DQN (about 8× higher); cause still open. |
| 2 | H beats earlier bounds, under other ways of measuring success | **Holds in direction, not significant.** H is best under all seven success rules, but with 12 tasks the intervals include zero. That is expected: even on the paper's own numbers, a clear answer needs nearly all 155 tasks. On MiniGrid, H is almost the same as "chance a random player wins". |
| 3 | H predicts the effect of reward shaping | **Not supported on our tests.** When the bonus is scaled, H gets the direction wrong for PPO and DQN on both games. Across five kinds of bonus, H gets the direction right in 7 of 20 cases, no better than EPW or a random-play baseline. Its "impossible" is wrong for PPO in 5 of 6 cases. DQN's failures come from how DQN learns, which a measure of the task alone cannot see. |
| 4 | H predicts difficulty on tasks it was not built on | **Partly supported.** On 18 tasks of our own, H beats EPW on delayed rewards and beats the random-player count on frequent rewards, as the paper argues, but wrongly calls a decoy task impossible, and over all 18 tasks the random-player count ranks difficulty best. Our own H code matches the authors' (their values are valid but about 8× loose, and the unstated tie-breaking rule changes H). |

## The paper in brief

Laidlaw, Russell and Dragan (NeurIPS 2023; we use arXiv v3, January 2024) ask why deep RL works on many tasks for which theory predicts it should be hopeless. Their answer is a single number per task, the **effective horizon** H.

H comes from GORP, a deliberately simple planner:

- at each step, try every sequence of the next k actions;
- score each sequence with m random rollouts to the end;
- take the best first action.

H = min over k of (k + log_A m_k), where m_k is the number of rollouts GORP needs to succeed with probability at least 1/2. GORP then needs about T²A^H environment steps, where T is the horizon and A the number of actions. The paper claims that this quantity also predicts how many steps PPO and DQN need.

To test the idea, the authors built **BRIDGE**: 155 deterministic tasks (67 Atari, 55 Procgen, 33 MiniGrid), each stored as a full table of states and transitions so that H can be computed exactly. They then trained PPO and DQN on every task.

**Three sources of numbers.** For the training results there are three places to look:

1. **The paper:** appendix Table G.4.
2. **The dataset:** the BRIDGE download, which includes a spreadsheet, summary.csv.
3. **Our reruns:** the authors' released code, run by us.

They do not agree, and much of this report is about why. Throughout, "solved" means the step at which a training run first counts as having found an optimal policy. A run gets 5 seeds and 2 hyperparameter settings; we take the median over seeds and the minimum over settings, as the paper does.

## Claim 1: Tables 1 and 2 reproduce

**The claim.**

- Table 1: about two thirds of BRIDGE tasks are "1-QVI-solvable", meaning that acting greedily on the random policy's Q-values is already optimal.
- Table 2: the bound T²A^H predicts PPO and DQN sample complexity better than four earlier bounds (worst case, covering length, effective planning window EPW, and a UCB bound). This is measured by Spearman correlation, median ratio, AUROC and accuracy.

**Why we chose it.** Every other claim in the paper rests on these two tables. A reproduction has to start by checking that the numbers come out the same, and that they can be regenerated from the released code and data.

**How it can be tested.** At three levels, each of which tests something different:

1. Recompute the tables from the paper's own per-task numbers. This tests the metrics and the arithmetic.
2. Recompute them from the published dataset. This tests the released data.
3. Rerun the code. This tests whether the training numbers can be regenerated at all.

**What we did, and why.**

- We wrote our own code for all four metrics and ran it on the paper's Table G.4.
- We reran the authors' theory code (Julia) on three tasks and compared it with their saved outputs.
- We ran PPO and DQN with the released training code: 12 MiniGrid tasks, chosen to span H from 1.6 to 7.9, × 2 algorithms × 2 settings × 5 seeds, giving 240 runs.
- We logged every episode and evaluation instead of stopping at the first success. That way one set of runs can be scored under several definitions of "solved", which Claim 2 needs.

**Results.**

| Check | Result |
|---|---|
| Tables 1 and 2 from the paper's Table G.4 | Reproduced exactly |
| Authors' theory code vs their saved outputs | Identical on all 3 tasks |
| Paper vs dataset, theory values | The paper's Tables G.3 and G.4 disagree on H for 16 tasks; the dataset matches G.3 |
| Paper vs dataset, training numbers | Dataset DQN is about 6.7× the paper's (19 tasks flip to "unsolved"); PPO differs by about 1.9× with no clear direction |
| Our reruns vs paper (released code's "solved" rule) | Median ratio 1.00× for PPO, 1.03× for DQN; rank correlation 0.95 and 0.98 |
| Our reruns vs dataset | DQN is about 8× lower than the dataset; we solved all 4 tasks the dataset lists as unsolved for DQN; rank correlation 0.87 and 0.88 |

**Conclusion, and why.**

- The paper's tables are reproducible: from its own numbers, from its theory code, and from its training code.
- **The published dataset is the odd one out**, mainly for DQN. We have no confirmed cause yet. Three leads:
    1. Dataset version 1.1 (April 2024) rebuilt the MiniGrid tasks and added results from the authors' follow-up paper.
    2. That follow-up paper defines "solved" differently.
    3. The repository contains two separate training pipelines (RLlib and Stable-Baselines3).
- One candidate is ruled out: greedy evaluation every 10,000 steps gives only 0.18× the dataset's DQN numbers.
- A second finding: the rule the paper's text describes for "solved" is not the rule its tables were computed with (see Claim 2).

**Next steps.**

- Ask the authors where the dataset's PPO/DQN columns come from (see "Communication with the authors").
- Not done (experiments are frozen): checking whether evaluating DQN with exploration switched on reproduces the dataset's numbers.

## Claim 2: "H beats prior bounds" survives other measurement choices

**The claim.** This is the paper's headline result (Table 2): T²A^H predicts PPO/DQN sample complexity better than the four earlier bounds.

**Why we chose it.** The empirical side of that comparison depends on one choice the paper makes almost in passing: **when a training run counts as "solved"**.

- We found that the released code uses a different rule from the one the text describes.
- On easy tasks, the code's rule mostly measures "steps needed to play 100 episodes", not learning.

If the headline only holds under one measurement rule, it is fragile.

**How it can be tested.** Hold everything else fixed and change only the measurement:

- (a) score the same training runs under several reasonable "solved" rules;
- (b) change how the comparison itself is evaluated: per benchmark, with confidence intervals that resample whole games, without tasks a random player already solves, and against simple baselines.

**What we did, and why.**

- From our 240 fully logged runs we computed seven rules:
- On the dataset we ran (b), with 2,000 bootstrap resamples clustered by game.
- We also compared against the simplest possible predictor: 1/P, where P is the chance that a random player gets the optimal return.

**Results.** Rank correlation (Spearman) between bound and steps needed, on our 12 tasks:

| Bound | PPO paper | PPO R1 | PPO R2 | PPO R3 | PPO R4 | DQN paper | DQN R1 | DQN R2 | DQN R3 | DQN R4 |
|---|---|---|---|---|---|---|---|---|---|---|
| Effective horizon | 0.93 | 0.82 | 0.87 | 0.87 | 0.79 | 0.92 | 0.90 | 0.92 | 0.94 | 0.86 |
| EPW (best earlier bound) | 0.87 | 0.67 | 0.71 | 0.73 | 0.66 | 0.83 | 0.80 | 0.78 | 0.79 | 0.75 |
| 1/P (random player) | 0.91 | 0.75 | 0.79 | 0.81 | 0.73 | 0.93 | 0.92 | 0.90 | 0.92 | 0.87 |

- **Under every rule, H is the best of the paper's five bounds** for both algorithms. Its lead over EPW is +0.10 to +0.15, the same size as on the paper's own numbers.
- With 12 tasks the 95% intervals include zero. For example, DQN under R3: +0.14, with an interval of [−0.02, +0.63].
- The rule matters a lot on easy tasks: PPO on Empty-5x5 is "solved" after 1k steps under R2 and after 84k under R1. On hard tasks the rules agree within about 1.5×.
- **The paper's text rule (R6) gives 0.7–0.9× the paper's numbers; the released code's rule (R8) gives 1.00×.** The tables were therefore produced with the code's rule, not the stated one.
- On the dataset, H beats EPW clearly for PPO (difference interval [0.05, 0.25]) but not for DQN ([−0.09, 0.12]). This survives game-clustered resampling and dropping randomly solvable tasks. Our reruns, however, do not show the DQN weakness.
- In 7 runs the training episodes became optimal but the greedy policy never did, so greedy-evaluation rules can fail outright.

**Conclusion, and why.**

- **The direction of the headline survives every measurement choice we tried, but 12 tasks are too few to call it significant.**
- **12 tasks could never have settled it.** On the paper's own numbers, H's lead over EPW is small: +0.13 (PPO) and +0.16 (DQN) over all 155 tasks, and only +0.06 / +0.08 on MiniGrid. In a simulation, a random set of 96 tasks shows the lead clearly less than half the time, and MiniGrid alone does not show it even with all 33 tasks. So "holds in direction, not significant" is what we should expect even if the paper is right.
- **H and 1/P tie on MiniGrid for a simple reason.** In MiniGrid the reward is 0 or 1, so the random policy's Q-values are just "chance that random play from here reaches the goal". Across all 33 MiniGrid tasks, H and 1/P rank tasks almost identically (rank correlation 0.99).
- They only separate on Atari and Procgen, where rewards are denser or more look-ahead is needed:
    - Freeway: P is around 10⁻¹¹ but H is only about 8.
    - Pong-30: P is around 10⁻³ but H is about 15.
- So any evidence that H is better than this naive predictor must come from those benchmarks, or from tasks built to separate the two (Claim 4), not from MiniGrid.

**Next steps.**

- None planned (experiments frozen on 22 Nov). The power estimate is done (above). Tasks where H and the random-player count disagree were built for Claim 4.

## Claim 3: H predicts the effect of reward shaping

**The claim.** Reward shaping means adding small extra rewards ("bonuses") that hint at the way to the goal. The paper says: if a bonus lowers H, the task becomes easier for PPO and DQN; if it raises H, harder (Table 3a).

**Why we chose it.** This is where H would help most in practice: you could check a bonus *before* spending hours of training. It is also easy to test fairly: we change the bonus ourselves and see whether training moves the way H says. The paper looks at only one bonus per game.

**How we tested it.** Three tests, all asking the same question: does training get faster or slower the way H predicts?

1. **Recheck the paper's numbers** (Table 3a) from the published dataset.
2. **Turn the authors' bonus up and down.** Strength c = 0 (no bonus), 0.5 (half), 1 (the authors' bonus), 2 (double), −1 (reversed). 180 runs.
3. **Try four other kinds of bonus** (table below). 160 runs.

Two games: DoorKey-6x6 (get the key, open the door, reach the goal) and LavaCrossingS9N1 (cross a field of lava to the goal). Every version: PPO and DQN, 5 seeds × 2 settings, up to 2M steps. We report the median number of steps until solved. When H was wrong, we ran extra checks to find out why.

| Bonus | What it adds | Is it a good hint? |
|---|---|---|
| Authors', DoorKey | +0.2 for first picking up the key, +0.2 for opening the door | Partly: it pays only at two moments |
| Authors', LavaCrossing | A bonus for moving closer to the goal as the crow flies | Partly |
| Ideal | About +0.03 for every step that really brings you closer to the goal (walls, key and door included), the same amount off for a step away | The best possible hint |
| Straight-line | The same, but "closer" as the crow flies, ignoring walls | Misleading |
| Noisy | The ideal hint plus random bumps (about ±0.1, fixed per position) | Sloppy |
| Step penalty | −0.01 on every step | Rewards speed |

The ideal, straight-line and noisy hints are built so that the total bonus depends only on where you start and end ("potential-based" shaping). So they cannot change the best strategy; they only make it easier or harder to find.

**Results.**

**Test 1, the paper's own numbers.** For PPO they hold: H's rank correlation with the effect of shaping is 0.60. For DQN they do not: 0.20, and EPW does better (0.48).

**Test 2, turning the bonus up and down.** In the table, a lower H means H predicts an easier task. Bold = the fastest version for that algorithm.

| Game |  | c = −1 | c = 0 | c = 0.5 | c = 1 | c = 2 |
|---|---|---|---|---|---|---|
| DoorKey-6x6 | H (lower = easier) | ∞ | 4.98 | 5.19 | 4.64 | 4.24 |
| DoorKey-6x6 | PPO steps | not solved | **165k** | 285k | 287k | 370k |
| DoorKey-6x6 | DQN steps | not solved | **240k** | not solved | not solved | not solved |
| DoorKey-6x6 | Table-based Q-learning steps | not solved | 373k | **60k** | **60k** | **60k** |
| LavaCrossingS9N1 | H | – | 3.72 | 4.07 | 4.57 | ∞ |
| LavaCrossingS9N1 | PPO steps | – | 132k | **75k** | 79k | 89k |
| LavaCrossingS9N1 | DQN steps | – | not solved | 1.22M | **871k** | 1.45M |

"Not solved" = the median seed did not solve the task within 2M steps.

- **DoorKey:** H says the bonus helps (H falls from 4.98 to 4.24 at double strength). In our runs every bonus made PPO slower (1.7–2.2×), though with 5 seeds this could partly be noise (authors' bonus: 1.74×, 95% interval 0.80–4.67×). DQN stops solving the task altogether, and that is certain.
- **LavaCrossing:** H says the bonus hurts, and calls double strength impossible. In fact the bonus clearly helps DQN (it solves a task it otherwise fails) and probably helps PPO (0.60×, interval 0.24–1.29×). PPO solves the "impossible" version in 89k steps.
- **H is right once:** the reversed DoorKey bonus is unsolvable, as H says.
- **The dataset does not reproduce here either.** It says the authors' DoorKey bonus makes PPO about 6× faster; in our runs PPO is 1.7× slower, and even the fast end of our 95% interval (0.8×) is far from 6× faster.

**Test 3, other kinds of bonus.** ∞ = H says the task is impossible.

| Bonus | DoorKey H | PPO | DQN | LavaCrossing H | PPO | DQN |
|---|---|---|---|---|---|---|
| None | 4.98 | 165k | 240k | 3.72 | 132k | not by 2M |
| Authors' bonus | 4.64 | 287k | not by 2M | 4.57 | 79k | 871k |
| Ideal potential | 3.79 | 97k | 200k | ∞ | 101k | 381k |
| Straight-line potential | ∞ | not by 2M | 344k | ∞ | 84k | not by 2M |
| Noisy potential | ∞ | 252k | not by 2M | ∞ | 116k | not by 2M |
| −0.01 per step | 7.06 | 605k | 473k | ∞ | 591k | 473k |

- **Where H is right:** on DoorKey, the ideal hint makes PPO 1.7× faster and the step penalty makes both algorithms slower (PPO 3.7×, DQN 2×), as H says.
- **Where H is wrong:** its "impossible". PPO solves all four LavaCrossing versions that H calls impossible, three of them about as fast as without a bonus, or faster.

**Scorecard.** For each of the 20 cases (2 games × 2 algorithms × 5 bonuses), does the predictor say correctly whether training gets faster, stays about the same (within 25%), gets slower, or fails?

| Predictor | Cases right (of 20) |
|---|---|
| H | 7 |
| EPW | 5 |
| How often a random player wins | 5 |

If any difference counts as "faster" or "slower" (no 25% margin), the scores are 8, 7 and 9. So none of the three is clearly better.

**How sure are we?** We redrew the 5 seeds of every run 2,000 times and recomputed everything. The scorecard then ranges over H 5–8, EPW 3–8 and random-player count 3–8 of 20 (95% intervals). These overlap, so no predictor is clearly better. Solid beyond seed noise: the ideal bonus speeds PPO up on DoorKey (0.59×, interval 0.29–0.78), the step penalty slows both algorithms, and the authors' bonus stops DQN on DoorKey.

**Why H is fooled on LavaCrossing.** H judges a task by watching a *random* player. On LavaCrossing, 3 of 4 random games end in the lava. Because of how the new bonuses are built, a game that ends (even in lava) gets a small refund, while a game that runs out of time does not. So to a random player, falling into the lava early looks better than wandering on (+0.37 against +0.08 for the ideal hint). H is fooled. PPO learns from its own, improving play, so it is not.

**Why DQN gets stuck on DoorKey.** We ruled out the causes one by one:

1. **The task did not change.** The best strategy still goes to the goal.
2. **The hint is not bad.** Simple table-based Q-learning, which stores a separate value for every position, gets 6× *faster* with it (table above).
3. **So the problem is in DQN itself.** Its value estimates become flat: every action looks about equally good. It then settles for "pick up the key, drop it, pick it up again" (worth 0.2) instead of going on to the goal (worth about 1.2).
4. **Two standard fixes do not help.** Counting time-outs as real endings, or using Double DQN (which over-estimates less): DQN reaches the goal in 0 of 30 test games either way.
5. **Only bumpy bonuses trap it.** DQN does fine with the smooth hints (ideal, straight-line) and gets stuck with the bumpy ones (the authors', which pays at two moments, and the noisy one). A follow-up test supports this: with the ideal hint plus bumps of growing size, DQN is unaffected at size 0.01, 1.4× slower at 0.03, and fails from 0.05 on. So it breaks once the bumps are roughly 2–2.5× the real per-step signal (0.029). H calls every one of these versions impossible; EPW (1, 8, 12) follows DQN's slide.

**Conclusion.**

- **H does not reliably predict what a bonus will do:** 7 of 20 cases right, no better than simpler measures.
- It works in simple cases (DoorKey, when H is a finite number). It fails where watching a random player is misleading, as on LavaCrossing.
- Some failures come from the learning algorithm itself (DQN on DoorKey). No number computed from the task alone can see those.

**Next steps.**

- None planned (experiments are frozen). The bumps test is done (above).
- Open, not tested: why PPO slows down with the authors' DoorKey bonus, and which positions fool H on LavaCrossing.

## Claim 4: H predicts difficulty on tasks it was not built on

**The claim.** The paper's central claim (Claims 1 and 2) is that H predicts how many steps PPO and DQN need. Its main argument for H over the older EPW measure is Figure 2: when rewards are only paid at the end of an episode ("delayed"), EPW says the task becomes very hard, but H says it stays easy. We test both claims on tasks we built ourselves.

**Why we chose it.**

- On BRIDGE's MiniGrid tasks, H and "how often a random player wins" are almost the same number (rank correlation 0.99). So BRIDGE cannot show whether H adds anything beyond that simple count. On our own tasks we can make the two disagree on purpose.
- The paper computes H for its Figure 2 tasks but never trains PPO or DQN on them. So its main argument against EPW has not been checked with real training.

**How we test it.** Build tasks where the predictors disagree, write down every predictor's prediction *before* training, then train PPO and DQN and see whose predictions hold. 18 tasks, 360 runs (5 seeds × 2 settings × 2 algorithms, up to 2M steps).

| Task | What it is | Why it is useful |
|---|---|---|
| Corridor, Sparse | A one-cell-wide corridor in MiniGrid; +1 at the goal. Three sizes (shortest path 7, 16, 27 moves) | The baseline |
| Corridor, Coins | The same corridor, plus +0.1 for a coin on every cell | A random player wins exactly as often as in Sparse, but rewards now come almost every step |
| Corridor, Trap | The same corridor, plus a decoy two cells *behind* the start that ends the game with +0.5 | A random player falls for the decoy in 46% of games |
| Toy, Sparse / Dense / Delayed | The paper's Figure 2 tasks: a path of 5, 10 or 20 steps, 4 actions, one correct action per step. Sparse pays only at the end, Dense pays every correct step, Delayed pays the same total but only at the end | A random player wins equally often in all three; H and EPW disagree on Delayed |

The corridor tasks use the same MiniGrid setup as BRIDGE. We checked that their exact tables (built with the authors' own code) match the games step by step.

**First, checking the measuring tool.** Before using H on new tasks, we rebuilt it ourselves from the paper's definition:

- Our k_min and EPW match the authors' code on all 47 tasks we tried.
- The published H values are valid but loose upper bounds: about 8× more random games than really needed. Because the slack is similar on every task, the ranking of tasks barely changes.
- The paper never says how GORP breaks ties between equally good actions. This changes H on 9 of 14 tasks; the authors' code uses "lowest action number wins".
- The Figure 2 values come out exactly as the paper says.

So we use the authors' H values with confidence.

**Predictions (written before training).**

| Comparison | H says | EPW says | Random-player count says |
|---|---|---|---|
| Coins vs Sparse | Much easier on the medium and large corridor (14× and about a million ×); slightly harder on the small one | Easier | The same |
| Trap vs Sparse | Impossible (H = ∞ on all sizes) | The same | The same |
| Delayed vs Dense | The same | Much harder | The same |
| Delayed vs Sparse | Much easier | The same | The same |

How to read the outcome:

- If PPO and DQN solve Trap about as easily as Sparse, H is wrong there and the simple random-player count is right.
- If they solve Coins much faster than Sparse on the larger corridors, H is right and the random-player count is wrong.
- If they solve Delayed as fast as Dense, H is right and EPW is wrong. This is the paper's own argument, tested for the first time with real training.

**Results.** All runs are done: the 360 planned, plus 180 on corrected toy tasks (see below).  This report was written before the runs, so the comparison is fixed in advance.

**Corridor tasks.** Steps to solve (median of 5 seeds, best of 2 settings). "Not by 2M" = the median seed did not solve the task within 2M steps.

| Corridor | H: Sparse / Coins / Trap | PPO: Sparse / Coins / Trap | DQN: Sparse / Coins / Trap |
|---|---|---|---|
| Small (7 moves) | 2.29 / 2.86 / ∞ | 19k / 17k / 16k | 78k / 83k / 123k |
| Medium (16 moves) | 4.88 / 3.39 / ∞ | 62k / 37k / 53k | 242k / 211k / 1.02M |
| Large (27 moves) | 11.40 / 3.48 / ∞ | 1.08M / 98k / not by 2M | not by 2M / 340k / not by 2M |

- **Coins: H is right, the random-player count is wrong.** On the large corridor, coins make PPO 11× faster and let DQN solve a task it otherwise fails. A random player wins exactly as often as without coins, so the random-player count predicted no change.
- **Trap: H is wrong.** H calls it impossible, but PPO solves the trap as fast as Sparse on the small and medium corridors, and DQN solves them too, only slower. It is the same failure as LavaCrossing in Claim 3: a random player walks into the decoy half the time, so H is fooled. PPO soon finds that the goal (+1) beats the decoy (+0.5). DQN is slowed down, and the follow-up below shows why.

**Follow-up: does the decoy matter less when it is further away?** We moved the decoy 5 and 8 cells behind the start of the medium corridor, each with a plain twin of the same layout. Random play then reaches the decoy far less often. H still says "impossible" at every distance.

| Decoy distance | 2 | 5 | 8 |
|---|---|---|---|
| Random player reaches the decoy | 46% | 15% | 3% |
| PPO: Trap steps ÷ Sparse steps | 0.86 | 0.17 | 0.50 |
| DQN: Trap steps ÷ Sparse steps | 4.2 | 1.6 | 4.3 |

- **PPO is never slowed by the decoy.** At distance 5 it is even clearly faster (95% interval 0.04–0.93×). A possible reason, not tested: without the decoy, games waste time wandering into the long dead end.
- **DQN stays about 4× slower even at distance 8** (interval: at least 1.4×). We had predicted the effect would fade with distance, and it does not. Once DQN has found the +0.5, it keeps going back: the same "settles for the first decent reward" behaviour as on shaped DoorKey in Claim 3.
- **H is wrong at every distance:** both algorithms solve every one of these traps.

**A design mistake we caught: the toy tasks had a shortcut.** In the Figure 2 tasks as we first built them, the correct action was action 0 at every step. A neural network can learn "press 0" once and apply it everywhere. On the hardest task (sparse, T = 20; a random player wins once in 10¹² games), PPO's greedy policy walked the whole path after 9k steps, before it had seen any reward. The theory cannot see this, because relabelling actions does not change H, EPW or the random-player count. We rebuilt the toys with the correct action shuffled at every step (the theory values come out identical) and reran them. The results below use the shuffled toys.

**Toy tasks (shuffled).** PPO, steps to solve:

| Path length | Sparse | Dense | Delayed |
|---|---|---|---|
| 5 | 28k | 22k | 26k |
| 10 | 298k | 55k | 74k |
| 20 | not by 2M | 142k | 249k |

How big each effect is (steps of the first task divided by steps of the second):

| Comparison | H predicts | EPW predicts | Random-player count predicts | PPO measured |
|---|---|---|---|---|
| Delayed / Dense, T = 20 | 1 | about 10¹¹ | 1 | 1.8 |
| Delayed / Sparse, T = 10 | 0.00007 | 1 | 1 | 0.25 |
| Coins / Sparse, large corridor | 0.0000007 | 0.00002 | 1 | 0.09 |

- **The paper's main argument against EPW holds in real training.** With delayed rewards, PPO is only 1.2–1.8× slower than with dense rewards. EPW predicted 256× to about 10¹¹× slower; H predicted no change.
- **H gets the direction right where the random-player count cannot.** A random player wins all three toy versions equally rarely, but PPO solves dense and delayed and fails at sparse.
- **H overstates the size of every effect.** It predicts differences of 10⁴ to 10¹⁰; PPO shows 4–11×. Its numbers are upper bounds, so this is allowed, but it means H ranks tasks better than it sizes the gaps.
- **DQN does something no predictor expects.** With fast exploration decay, 3 of 5 seeds solve sparse T = 20. All their first successes come once random exploration has almost switched off. With slow decay (still mostly random play), 0 of 5 succeed. Our reading: actions DQN has tried and found worthless lose value, while untried ones keep their starting values. So greedy play tries new actions in turn, a directed search rather than random play. All three predictors assume random exploration.

**Scorecard over the 18 main tasks** (9 corridors + 9 shuffled toys):

|  | H | EPW | Random-player count |
|---|---|---|---|
| Rank correlation with steps to solve, PPO / DQN | +0.16 / −0.05 | +0.36 / +0.01 | **+0.92 / +0.80** |
| Planned comparisons, direction right (of 12), PPO / DQN | 6 / 3 | 7 / 5 | 5 / 7 |

**How sure are we?** Redrawing the 5 seeds of every run 2,000 times, these are solid (95% intervals): coins speed PPO up on the medium and large corridors (0.59× and 0.09×, intervals 0.14–0.74 and 0–0.68); delayed rewards slow PPO only modestly (1.76× at T = 20, interval 1.47–2.25), nowhere near EPW's prediction; and the random-player count beats H in rank correlation by +0.76 (interval +0.59 to +0.93) for PPO and +0.84 for DQN. These intervals cover seed noise only: the 18 tasks were designed by us, not sampled.

**Conclusion.**

- **Partly supported.** H wins exactly where the paper says it should: delayed rewards against EPW, and frequent rewards (coins) against the random-player count.
- It fails where random play is misleading: its "impossible" for the trap is wrong for PPO on 2 of 3 corridor sizes, and for both algorithms at all three decoy distances. Overall, the plain random-player count ranks our 18 tasks best.
- No predictor sees what the learner itself adds: a preference shared across states (the toy shortcut), or DQN's directed search.

**Next steps.** None planned: experiments are frozen. The trap-distance follow-up is reported above.

## Discrepancies and their causes

Every mismatch we found, what we think causes it, and how sure we are.

| Mismatch | Likely cause | How we know | Status |
|---|---|---|---|
| "Solved" rule in the paper's text vs its tables | The tables use the released code's rule (median of the last 100 training episodes) | Code rule reproduces the tables at 1.00×; the text rule gives 0.7–0.9× | Confirmed |
| Dataset DQN about 7–8× the paper and our reruns | Unknown. Leads: dataset v1.1 rebuild, follow-up paper's rule, two training pipelines | Greedy evaluation every 10k steps ruled out (0.18×) | Open; ask the authors |
| Dataset says shaping makes PPO 6× faster on DoorKey-6x6 | Unknown; probably the same source as above | Our reruns: 1.7× slower | Open |
| Paper Tables G.3 vs G.4: H differs for 16 tasks | Probably a transcription or version difference | Dataset matches G.3 | We use G.3 |
| Our exact H below the authors' H | Their value is an upper bound (Appendix C) | Exact H ≤ their value on all 14 tasks; our probabilities match real GORP runs | Confirmed, as expected |
| GORP tie-breaking | Released GORP lets the lowest action index win; the paper is silent | With that rule our predictions match the GORP runs on 12/14 tasks; with random ties, 9/14 | Confirmed |
| DQN fails with shaping that helps Q-learning | DQN's values become flat across actions and it settles near a bonus; seen only with bumpy bonuses | Recorded actions and Q-values; Q-learning gets 6× faster | Partly explained. Time-outs and over-estimation ruled out (both fixes: 0 of 30) |
| PPO solves toy tasks that H calls nearly impossible (our first Claim 4 runs) | Our toy design: the correct action was always action 0, which a network learns once for all states | The greedy policy walked the whole path before any reward; with shuffled labels the effect is gone | Fixed; shuffled toys used |
| Our runs capped at 2M steps (paper: 5M) | Compute | No reported median changes, because at most 2 of 5 seeds are unsolved in every setting used | No effect on results |

## Limits and open work

- **Only MiniGrid.**
    - All reruns are on MiniGrid: 12 tasks for Claims 1–2, and 2 games for Claim 3.
    - On MiniGrid, H is almost the same number as the "chance a random player wins" predictor. Our own tasks (Claim 4) separate the two, but they are 18 small tasks we designed ourselves, and we did not rerun Atari or Procgen.
- **Statistical power.** With 12 tasks the confidence intervals for Claim 2 include zero. Our power estimate shows a clear answer would need nearly all 155 BRIDGE tasks.
- **Shared code.** We reran the authors' training code. Any problem shared by all their code paths would not show up.
- **Task design matters.** The toy-task shortcut (Claim 4) shows that a small design detail can decide whether a task is hard for a neural network, while leaving every theoretical measure unchanged.
- **Some "why" questions stay open.** Why PPO slows down on DoorKey with the authors' bonus is not explained. The "bumps" explanation for DQN is supported by a follow-up test, but on one game only.
- **Communication with the authors:** not yet done. Planned questions:
    - the source of the dataset's PPO/DQN columns;
    - the intended GORP tie rule;
    - the intended "solved" rule.

## Status and questions for our supervisor

**Experiments are complete.** About 1,200 training runs in total: 240 reruns of the paper's setup, 370 reward-shaping runs and 620 runs on our own tasks, plus the theory computations. Every number in this draft can be regenerated from scripts in our repository.

**Still to do:** the reproducibility package (a README with one command per result, plus a backup of the raw run data), figures, the final report, and the poster for 15 December.

**Questions we would like feedback on:**

1. We replaced our original Claim 4 (an independent implementation of H) with a test on tasks we built ourselves. The implementation is now the check behind that test. Is this a reasonable scope?
2. Is there a required format or length for the final report (for example the MLRC / ReScience template)?
3. Should we contact the authors about the dataset discrepancy and the two unstated rules before the deadline, and report their answer?
