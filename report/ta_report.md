> Snapshot of the Claude Doc "Effective Horizon Reproduction: What We Did, Step by Step" (https://claude.ai/artifact/Vkvnz1RufsvD7xLykHVxwB), taken 10 Dec 2026. The live doc is the master copy.

# Effective Horizon Reproduction: What We Did, Step by Step

We tested four claims of Laidlaw, Russell and Dragan, *Bridging RL Theory and Practice with the Effective Horizon* (NeurIPS 2023). The paper says one number per task, the **effective horizon H**, predicts how many training steps deep RL needs. This report tells, claim by claim, what we tried, what came out, and what we did next because of it. In total we ran about 1,830 training runs (PPO and DQN) plus the theory computations.

| # | Claim | Our verdict |
|---|---|---|
| 1 | The paper's results can be regenerated | **Reproduced.** Our reruns match the paper. The published dataset does not (DQN about 8× off); we don't know why |
| 2 | H predicts training cost better than earlier theory, however "solved" is measured | **Holds in direction, not significant** with our 12 tasks, which is what we should expect even if the paper is right |
| 3 | H predicts whether a reward bonus helps | **Partly supported.** On the authors' own bonuses H gets the direction right most often, but not the size |
| 4 | H predicts difficulty on new tasks | **Partly supported.** Right where the paper argues it should be, wrong when random play is misleading |

## Words used in this report

| Term | What it means |
|---|---|
| **Task** | One environment from the paper's BRIDGE collection (Atari, Procgen or MiniGrid games, cut to a short horizon so every state can be listed in a table). We trained only on MiniGrid: small grid worlds where an agent walks to a goal |
| **Sample complexity** | How many environment steps a training run needs until it counts as "solved" (has found the best possible behaviour). Per task: median over 5 random seeds, best of 2 hyperparameter settings, as in the paper |
| **"Solved" rule** | The test that decides *when* a run counts as solved, for example "the agent's best-guess policy gets the top score", or "most recent training games get the top score". The paper's text and its code use different rules |
| **GORP** | A deliberately simple planner from the paper: at each step, try every sequence of the next k actions, score each with m random games played to the end, take the best first action |
| **H, effective horizon** | H = k + log_A(m): how far GORP must look ahead (k) plus how many random games it needs per option (m), counted in units of the number of actions A. Lower H = easier task. The paper turns it into a predicted step count T²·A^H, where T is the episode length |
| **EPW** | The best earlier measure: how many steps ahead you must look, counting only rewards inside that window, to pick the right action. Its prediction is T²·A^W |
| **1/P** | P = the chance that one completely random game gets the best possible score. 1/P is roughly how many random games you need before one wins. We use it as the simplest possible predictor |
| **Spearman correlation** | Do two lists put the tasks in the same order? 1 = same order of difficulty, 0 = unrelated |
| **95% interval** | The range we are 95% sure contains the true value, from resampling. If it contains 0 (or 1× for ratios), the effect could be noise |

## Claim 1: Can the paper's results be regenerated?

**The claim.** Table 1: about two thirds of tasks are "1-QVI-solvable", meaning that simply acting on what random play suggests is already the best behaviour. Table 2: the H-based prediction T²·A^H ranks PPO and DQN sample complexity better than four earlier bounds (Spearman 0.81 for PPO, 0.74 for DQN). **Why we chose it:** every other claim rests on these tables.

**Step 1. Recompute the tables from the paper's own per-task numbers.** We typed in the paper's appendix table of results for all 155 tasks and wrote our own code for the four metrics. *Result:* both tables come out exactly (for example, Table 1's 80 tasks that are both 1-QVI-solvable and solved by PPO, and every Table 2 value). *So:* the paper's arithmetic is right, and our metric code can be trusted for the rest of the study.

**Step 2. Rerun the authors' theory code.** On 3 tasks we recomputed H and the other bounds with the authors' code. *Result:* identical to their saved files, and GORP solved Freeway-10 in 8,700 steps, below its predicted 11,100. *So:* the theory side is reproducible.

**Step 3. Compare the paper with the published dataset.** The dataset download has its own results spreadsheet, which should hold the same numbers. *Result:* the theory values and GORP agree, but the training numbers do not: dataset DQN is about 6.7× higher and 19 tasks flip to "unsolved". We also found the paper's two appendix tables disagree with each other on H for 16 tasks. *So:* two published sources say different things, and only training ourselves can tell which is right.

**Step 4. Rerun the training code.** We trained PPO and DQN with the authors' code and settings on 12 MiniGrid tasks (H from 1.6 to 7.9): 12 tasks × 2 algorithms × 2 settings × 5 seeds = 240 runs. We logged every game instead of stopping at the first success, so the same runs could later be scored with any "solved" rule (Claim 2).

| Comparison (median ratio of steps) | PPO | DQN |
|---|---|---|
| Our reruns ÷ paper | **1.00×** | **1.03×** |
| Our reruns ÷ dataset | 0.62× (dataset higher) | **0.12×** (dataset about 8× higher) |
| Rank agreement (Spearman) with paper / with dataset | 0.95 / 0.87 | 0.98 / 0.88 |

*How to read it:* 1.00× means our runs need the same number of steps as the paper. *Result:* our runs match the paper almost perfectly, and we solved all 4 tasks the dataset lists as unsolved for DQN. *So:* the paper is reproducible; the dataset's DQN column is the odd one out.

**Step 5. Why does the dataset differ?** We tried to regenerate the dataset's DQN numbers with other "solved" rules computed from our runs, including checking the agent only every 10,000 steps as the code does. *Result:* none comes close (the closest gives 0.18× the dataset). *So:* **we don't know the cause.** Our best guess is a later dataset rebuild (v1.1, April 2024) with the follow-up paper's "solved" rule; only the authors can confirm this.

## Claim 2: Does "H beats earlier bounds" survive other ways of measuring?

**The claim.** The paper's headline (Table 2): H predicts sample complexity better than earlier theory. **Why we chose it:** while checking the code we found that its "solved" rule is not the one the paper's text describes. The code declares success when the median of the last 100 training games gets the top score, and only checks after 100 games. On the easiest task (Empty-5x5) this measures "time to play 100 games" (about 5,300 steps), not learning. If the headline depends on that choice, it is fragile.

**Step 1. Stress-test the comparison without training.** On the paper's and the dataset's numbers we changed how the comparison is judged: resampling whole games instead of single tasks, dropping tasks a random player already solves, and splitting by benchmark. *Result:* H's lead over EPW survives all of this for PPO on both sources and for DQN on the paper's numbers, but not for DQN on the dataset's numbers (95% interval of the lead: −0.09 to +0.12). We also found that the plain random-play predictor 1/P comes close to H (Spearman 0.69 vs 0.81 for PPO). *So:* the DQN weakness might be real or an artefact of the dataset; only our own runs can tell.

**Step 2. Score our 240 runs under several "solved" rules.** Because we logged every game, we could score each run under seven rules without retraining. The main four:

- R1: the agent's best-guess (greedy) policy gets the top score for the first time;
- R2: more than half the games in one training batch get the top score (the rule in the paper's text);
- R3: the median of the last 100 training games gets the top score (the rule in the code);
- R4: the greedy policy gets the top score 3 checks in a row (strictest).

| Predictor | PPO R1 | PPO R2 | PPO R3 | PPO R4 | DQN R1 | DQN R2 | DQN R3 | DQN R4 |
|---|---|---|---|---|---|---|---|---|
| H | **0.82** | **0.87** | **0.87** | **0.79** | 0.90 | **0.92** | **0.94** | 0.86 |
| EPW (best earlier bound) | 0.67 | 0.71 | 0.73 | 0.66 | 0.80 | 0.78 | 0.79 | 0.75 |
| 1/P (random player) | 0.75 | 0.79 | 0.81 | 0.73 | **0.92** | 0.90 | 0.92 | **0.87** |

*How to read it:* each number is the Spearman correlation between a predictor and our measured steps over the 12 tasks; higher = better ranking; bold = best in the column. *Result:* under every rule, H is the best of the paper's five bounds, ahead of EPW by +0.10 to +0.15, the same size as in the paper. The dataset's DQN weakness does not reappear. But with 12 tasks every 95% interval of the lead includes 0 (e.g. DQN R3: +0.14, interval −0.03 to +0.69). The rules disagree a lot on easy tasks (PPO on Empty-5x5: 1k steps under R2, 84k under R1) and agree within about 1.5× on hard ones. Two extra rules settled which rule the paper used: the code's full rule gives 1.00× the paper's numbers, the text's rule 0.7–0.9×. *So:* the direction is robust, the paper's tables were made with the code's rule, and the open question is whether "not significant" is a problem.

**Step 3. Could 12 tasks ever have been enough?** We drew random subsets of the paper's own 155 tasks and checked how often H's lead over EPW comes out significant. *Result:* with 12 tasks, 0–2% of the time; with 96 tasks, under half the time. On MiniGrid alone it is never significant, even with all 33 tasks. *So:* "holds in direction, not significant" is the expected outcome even if the paper is right. H's advantage is real but small.

**Step 4. Why does the random player tie with H?** *Result:* on MiniGrid the reward is 1 for reaching the goal and 0 otherwise. The values GORP looks at are then simply "chance that random play from here reaches the goal", so H is almost a rescaled 1/P: across all 33 MiniGrid tasks they rank tasks almost identically (Spearman 0.99). They only part ways on Atari, for example Freeway (random play almost never wins, but H is moderate because rewards come often) and Pong-30 (random play wins fairly often, but H is high because you must look ahead). *So:* MiniGrid cannot show whether H adds anything beyond counting random wins. This is why we built tasks where they disagree (Claim 4).

## Claim 3: Does H predict whether a reward bonus helps?

**The claim.** Reward shaping adds small bonuses that hint at the way to the goal. The paper says: if a bonus lowers H, training gets faster; if it raises H, slower (Table 3a). **Why we chose it:** H would let you check a bonus before hours of training, and we can control the bonus.

**Step 1. Recheck the paper's numbers from the dataset.** *Result:* it holds for PPO (Spearman 0.60 between predicted and real change) but not for DQN (0.20; EPW 0.48), and predicting "no change" is closer in size. *So:* we tested it directly.

**Step 2. Turn the authors' bonus up and down.** On two games, DoorKey-6x6 (get a key, open a door, reach the goal) and LavaCrossingS9N1 (cross a lava field), we scaled the authors' bonus by a strength c: 0 = none, 1 = the authors', 2 = double, −1 = reversed. 180 runs.

| Game |  | c = −1 | c = 0 | c = 0.5 | c = 1 | c = 2 |
|---|---|---|---|---|---|---|
| DoorKey-6x6 | H (lower = easier) | ∞ | 4.98 | 5.19 | 4.64 | 4.24 |
|  | PPO steps | not solved | **165k** | 285k | 287k | 370k |
|  | DQN steps | not solved | **240k** | not solved | not solved | not solved |
| LavaCrossing | H | – | 3.72 | 4.07 | 4.57 | ∞ |
|  | PPO steps | – | 132k | **75k** | 79k | 89k |
|  | DQN steps | – | not solved | 1.22M | **871k** | 1.45M |

*How to read it:* H = ∞ means "impossible"; "not solved" = not within 2M steps; bold = fastest. c = −1 on LavaCrossing is left out because it changes the best behaviour. *Result:* H gets the direction wrong on both games. On DoorKey it predicts that bonuses help, but they slow PPO and stop DQN within 2M. On LavaCrossing it predicts they hurt (and that double strength is impossible), but only with them does DQN solve it within 2M, and PPO solves the "impossible" version in 89k steps. H is right only that the reversed bonus is unsolvable. *So:* two questions. Why does DQN break on DoorKey, and why is H fooled on LavaCrossing?

**Step 3. Why does DQN break on DoorKey?** We ruled out causes one at a time:

1. *Did the bonus change the task?* No: we solved the bonus task exactly, and the best behaviour still goes to the goal.
1. *Is the bonus a bad hint?* No: simple table-based Q-learning, which stores a separate value for every state, gets about 6× faster with it (373k → 60k steps).
1. *What does DQN actually do?* We recorded its actions and value estimates. Its values become inflated and almost equal for all actions, and it repeats a do-nothing bonus action ("pick up", "toggle") in place, or picks up and drops the key, worth 0.2, instead of the goal, worth 1.4.
1. *Do the two standard fixes help?* Counting time-outs as real endings, and Double DQN (which over-estimates less): 0 of 30 test games reach the goal either way.

*So:* the failure is in how DQN learns with a neural network (it spreads "bonus actions are good" to every state), not in the task. No number computed from the task alone, H included, can see this.

**Step 4. Is H only wrong for the authors' bonus?** We built four other bonus kinds: an *ideal* hint (a small reward for every step that really brings you closer to the goal), a *straight-line* hint (closer as the crow flies, ignoring walls), a *noisy* hint (ideal plus random bumps), and a *step penalty* (−0.01 per step). 160 runs.

| Bonus | DoorKey H | PPO | DQN | LavaCrossing H | PPO | DQN |
|---|---|---|---|---|---|---|
| None | 4.98 | 165k | 240k | 3.72 | 132k | not solved |
| Ideal | 3.79 | **97k** | **200k** | ∞ | 101k | 381k |
| Straight-line | ∞ | not solved | 344k | ∞ | 84k | not solved |
| Noisy | ∞ | 252k | not solved | ∞ | 116k | not solved |
| Step penalty | 7.06 | 605k | 473k | ∞ | 591k | 473k |

*Result:* where H is a finite number on DoorKey it is right: the ideal hint speeds PPO up 1.7×, the step penalty slows both. But its "impossible" is wrong for PPO in 5 of 6 cases. Over 20 cases (2 games × 2 algorithms × 5 bonuses, counting the authors' bonus from Step 2), predicting faster / same / slower / fails: **H 7, EPW 5, 1/P 5 right**. With seed resampling these overlap (H 5–8, the others 3–8), so no predictor is clearly better.

*Why H is fooled on LavaCrossing:* H judges a task by watching a random player, and 3 of 4 random games end in the lava. With these bonuses a game that ends, even in lava, gets a small refund and a time-out does not, so to a random player dying early looks better, and H calls the task impossible. PPO learns from its own improving play, so it is not fooled.

**Step 5. Test the "bumps" explanation for DQN.** DQN failed only with the two bonuses that have local bumps (the authors', which pays at the key and the door; the noisy one). So we added bumps of growing size to the ideal hint, with predictions written first. *Result:* DQN is unaffected at size 0.01, 1.4× slower at 0.03, and fails from 0.05: it breaks once bumps are about twice the real per-step signal (0.029). We had predicted it would break earlier, as soon as bumps exceed the signal. H calls every version impossible; EPW follows DQN's slide.

**Step 6. Rerun the paper's own test on 14 games.** Table 3a uses the authors' four bonuses (distance, key pickup, door opening, both); we trained on their shaped versions of our 14 games: 32 pairs, 600 runs, predictions written first.

|  | PPO | DQN |
|---|---|---|
| Direction right (of 32): H / EPW / 1/P | 18 / 12 / 11 | 15 / 7 / 5 |
| H ranking (Spearman), ours | 0.37 | 0.24 |
| H ranking, dataset | 0.55 | −0.06 |
| Size error: H / "no change" | 1.9× / 1.3× | 5.2× / 1.5× |

*How to read it:* size error = typical factor between predicted and measured change (1 = exact). *Result:* H points the right way more often than the simpler measures, but its ranking is weaker than the dataset's and within noise, and "no change" sizes effects better. Every bonus for picking up the key stops DQN within 2M (11 of 12 pairs); door and distance bonuses never do. *So:* the direction part of Table 3a survives our runs; the size part does not.

**Conclusion.** Partly supported: on the authors' bonuses H predicts the direction better than simpler measures, but not the size. It fails when random play is misleading, and some DQN failures come from the learner itself.

## Claim 4: Does H predict difficulty on tasks we built ourselves?

**The claim.** The paper's central idea (Claims 1–2) is that H predicts training cost. Its main argument against EPW is Figure 2: when the reward only comes at the end ("delayed"), EPW says the task becomes very hard, but H says it stays easy. **Why we chose it:** Claim 2 showed that on BRIDGE's MiniGrid tasks H is almost the same number as the random-play count 1/P, so BRIDGE cannot show whether H adds anything. And the paper never trains PPO or DQN on its Figure 2 tasks, so its main argument was untested in practice.

**Step 1. Check the measuring tool.** Before relying on H for new tasks, we wrote our own H code from the paper's definitions. *Result:* our k (look-ahead depth) and EPW match the authors' on all 47 tasks we tried. Their published H values are valid but loose: 2–13× more random games than really needed (median about 8×), so the ranking barely changes. We also found the paper never says how GORP breaks ties between equally good actions; the code uses "lowest action number wins", and this changes H on 9 of 14 tasks. *So:* we can use the authors' H values with confidence.

**Step 2. Build tasks where the predictors disagree, and write predictions down before training.** 18 tasks, 360 runs:

| Task | What it is | Why it is useful |
|---|---|---|
| Corridor, Sparse | A one-cell-wide MiniGrid corridor, +1 at the goal; 3 sizes (7, 16, 27 moves) | Baseline |
| Corridor, Coins | Same, plus +0.1 for a coin on every cell | Random play wins as often as in Sparse, but rewards come almost every step: H says easier, 1/P says the same |
| Corridor, Trap | Same, plus a decoy 2 cells *behind* the start that ends the game with +0.5 | Random play falls for the decoy in 46% of games: H says impossible, 1/P says the same as Sparse |
| Toys: Sparse / Dense / Delayed | The paper's Figure 2 tasks: a path of 5, 10 or 20 steps, 4 actions, one right action per step. Dense pays each right step, Delayed pays the same total only at the end | H and EPW disagree on Delayed |

**Step 3. Corridor results.**

| Corridor | H: Sparse / Coins / Trap | PPO steps: Sparse / Coins / Trap | DQN steps: Sparse / Coins / Trap |
|---|---|---|---|
| Small | 2.29 / 2.86 / ∞ | 19k / 17k / 16k | 78k / 83k / 123k |
| Medium | 4.88 / 3.39 / ∞ | 62k / 37k / 53k | 242k / 211k / 1.02M |
| Large | 11.40 / 3.48 / ∞ | 1.08M / 98k / not solved | not solved / 340k / not solved |

*How to read it:* compare each column with Sparse. *Result:* **Coins: H right, 1/P wrong.** On the large corridor coins make PPO 11× faster and let DQN solve it. **Trap: H wrong.** PPO solves the small and medium traps as fast as Sparse, and DQN solves them too, only slower. It is the LavaCrossing failure again: random play walks into the decoy, so H is fooled, while PPO soon learns that +1 beats +0.5.

**Step 4. A design mistake we caught in the toys.** In our first toys, the right action was always action 0. A network can learn "press 0" once for every state: PPO walked the hardest path (a random player wins once in 10¹² games) before it had ever seen a reward. The theory cannot see this, because relabelling actions does not change H, EPW or 1/P. We rebuilt the toys with the right action shuffled at every step (theory values identical) and reran 180 runs.

| Comparison (PPO, ratio of steps) | H predicts | EPW predicts | 1/P predicts | Measured |
|---|---|---|---|---|
| Delayed ÷ Dense, path 20 | 1 | about 10¹¹ | 1 | 1.8 |
| Delayed ÷ Sparse, path 10 | 0.00007 | 1 | 1 | 0.25 |
| Coins ÷ Sparse, large corridor | 0.0000007 | 0.00002 | 1 | 0.09 |

*How to read it:* below 1 = the first task is faster. *Result:* **the paper's argument against EPW holds in real training**: delayed rewards slow PPO only 1.2–1.8×, not the 256× to 10¹¹× EPW predicts. H also gets the direction right where 1/P cannot (sparse is much harder than delayed). But **H overstates every effect**, by 10⁴ to 10¹⁰ instead of the 4–11× we see. Its numbers are upper bounds, so this is allowed, but it means H ranks better than it sizes.

**Step 5. Does the decoy matter less further away?** We moved it 5 and 8 cells behind the start of the medium corridor; random play then reaches it in only 15% and 3% of games, but H still says impossible. *Result:* PPO is never slowed (at distance 5 it is even faster, 0.17×). DQN stays about 4× slower even at distance 8, against our prediction that the effect would fade. Once DQN finds the +0.5 it keeps going back: the same "settles for the first decent reward" behaviour as with bonuses in Claim 3.

**Step 6. Overall scorecard on the 18 tasks.** Spearman correlation with measured steps (PPO / DQN): **1/P +0.92 / +0.80**, EPW +0.36 / +0.01, H +0.16 / −0.05. 1/P's lead over H is beyond seed noise (+0.76, interval +0.59 to +0.93 for PPO). These tasks were designed by us to make predictors disagree, so this is not a fair average over "typical" tasks.

One more surprise: DQN solved the sparse 20-step toy in 3 of 5 seeds once exploration had almost stopped, a directed search no predictor assumes.

**Conclusion.** Partly supported. H wins exactly where the paper argues it should (delayed rewards against EPW, frequent rewards against 1/P), but it is fooled when random play is misleading (decoys), and it overstates effect sizes.

## Limits and open questions

**Limits.**

- **Only MiniGrid was retrained.** Atari and Procgen need image-based networks, which we could not afford on CPUs. That matters most for Claim 2, because Atari is where H and the random-play count disagree.
- **Few tasks.** 12 tasks for Claims 1–2 and 14 games for Claim 3 give wide intervals. Claim 4's 18 tasks were designed by us, not sampled.
- **Same code.** We reran the authors' training code, so a problem shared by all their code would not show up.
- **Small design details matter.** The toy shortcut (Claim 4) changed results completely while leaving every theory value unchanged.
- **Runs capped at 2M steps** (paper: 5M). For the 240 reruns this changes no number (at most 2 of 5 seeds unsolved per setting); in Claims 3–4, "not solved" means not within 2M.

**What we could not explain.**

| Open question | Our best guess |
|---|---|
| Why the dataset's DQN numbers are about 8× the paper's | A later dataset rebuild with the follow-up paper's "solved" rule or a second training pipeline. Needs the authors |
| Why the authors' bonus slows PPO on DoorKey | Partly seed noise; possibly the early bonuses distract PPO from the rarer goal reward |
| Why a distant decoy makes PPO faster | The decoy ends wasted wandering games early |
| Which rules the paper intended ("solved", GORP tie-breaking) | Not stated in the paper; we use what the code does |

We plan to ask the authors about the first and last points.
