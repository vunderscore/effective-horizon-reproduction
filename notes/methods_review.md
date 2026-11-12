# Are our tests enough? A review against published reproducibility studies

*12 Nov 2026. Roadmap step 2. Sources at the end.*

## Result first

Our tests cover what a typical reproduction does: numbered claims, each reproduced and then stress-tested. What they lack, compared with good published reproductions, is **explaining** results. Strong reports do three things we mostly do not do yet:

1. When numbers disagree, they find the unstated detail behind it and **test both readings**.
2. They run **targeted experiments to explain *why*** a result happened, not only *whether* it holds.
3. They **report uncertainty for every claim**, and say when a test is too small to decide.

Below is how good reports are built, then a claim-by-claim gap check with the tests we should add.

## 1. How good reproducibility reports are built

We read four ML Reproducibility Challenge reports published in ReScience C (none is RL; they are listed in the Sources), one RL reproduction under review at ReScience, and the RL methodology papers on reporting.

- **Claims are numbered and tied to a figure or table** of the original paper. Each claim gets its own experiment and its own verdict.
  - Example: the "Pure Noise" report lists four claims and has one subsection with one table per claim.
- **Two kinds of results are kept apart:** "results reproducing the original paper" and "results beyond the original paper".
  - The second kind covers new datasets or environments, ablations, hyperparameter sensitivity, and stronger baselines.
- **Every discrepancy gets a cause, and the cause is tested where possible.**
  - The "Pure Noise" authors found that earlier work used different subsets and normalisation constants. They then ran both versions to show the effect.
  - The semantic-parsing report found that small differences in how exact-match accuracy was computed changed a score by up to about 80%.
  - The RL path-planning reproduction found an unstated rule (does a collision end the episode?). With identical rewards and settings, the two readings gave 100% vs 0% success.
  - This is exactly the kind of finding we have: the "solved" rule, and the GORP tie rule.
- **Ambiguities are resolved by asking the authors**, and the report says so. Most reports have a "communication with original authors" paragraph.
- **Uncertainty is reported, not just point estimates.**
  - RL-specific guidance (Agarwal et al. 2021, *Statistical Precipice*):
    - give interval estimates (stratified bootstrap CIs);
    - prefer robust aggregates (interquartile mean) over plain means or medians;
    - report a "probability of improvement" when comparing methods;
    - publish all runs.
  - Patterson et al. (2024, *Empirical Design in RL*) adds:
    - hyperparameter sensitivity and experimenter bias must be addressed;
    - small illustrative experiments should be designed to isolate one mechanism.
- **A "what was easy / what was difficult" section** and an honest compute budget.

## 2. Gap check, claim by claim

### Claim 1: Tables 1–2 reproduce

*Enough?* Yes for reproducing the tables, but **not for explaining the dataset**: its DQN numbers are about 8× ours, and we have no tested cause. New leads from this review:

1. **The dataset was rebuilt.** Version 1.1 of the dataset (April 2024) "fixed an issue with constructing MiniGrid MDPs that sometimes led to mismatches between the Python environments and tabular representations". It also added results from the authors' follow-up paper. So the dataset's numbers may come from a later rerun, not the runs behind the paper.
2. **The follow-up paper uses a different "solved" rule:** evaluate every 10,000 steps over 100 episodes, solved when the *mean* evaluation return is optimal.
   - If DQN is evaluated with its exploration still on (SB3's non-deterministic prediction is ε-greedy), this rule would make DQN look much slower, especially with the 5M-step ε decay.
   - This fits "DQN much worse, PPO roughly the same". It is an untested guess.
3. **The authors' repo has two trainers**, RLlib and Stable-Baselines3. The paper's numbers could come from one and the dataset's from the other.

*Tests to add:*
- (a) Score our 240 runs with the follow-up paper's rule. **Done for greedy evaluation (R7):** it gives DQN 0.18× the dataset, so it does not explain the gap. Testing ε-greedy evaluation still needs a few short reruns.
- (b) Compare the optimal returns used before and after the v1.1 fix where we can.
- (c) Email the authors with the specific question.

### Claim 2: H beats prior bounds, under other success rules

*Enough?* The direction is clear, but **12 MDPs cannot decide it**: our confidence intervals include 0. Also missing:

- **The paper's own rule.** R1 or R2, whichever comes first, needs no new runs.
- **A power estimate:** how many MDPs would a +0.1 Spearman difference need? This tells us whether more runs are worth it.
- **More MDPs, if the power estimate says it helps.** Training needs only the gym environment and the optimal return from `summary.csv`, not the large MDP files. So the other ~20 MiniGrid MDPs could be added, with one setting per algorithm to keep the cost down.
- **The "why" behind two findings:**
  - (i) The rules disagree on easy MDPs because of floors: R3 needs 100 episodes; greedy evaluation lags a stochastic policy. We can show this directly with episode counts.
  - (ii) Why does 1/P(random episode optimal) predict as well as H? In 0/1-reward MDPs, both are driven by how often random play succeeds. We will measure how closely H tracks log 1/P across the dataset.

### Claim 3: H predicts the effect of reward shaping

*Enough?* **No.** We show *that* H misses DQN's response, not *why*, and only for one kind of shaping. What the shaping literature says matters:

- **Potential-based shaping** (Ng, Harada & Russell 1999) adds F = γΦ(s′) − Φ(s). It provably never changes the optimal policy. In episodic tasks this requires Φ = 0 at the end of the episode (Grzes 2017).
  - Otherwise the agent can be steered towards a worse ending. Time limits count as endings too.
- **Non-potential bonuses can be "farmed".** The classic example is Randløv & Alstrøm's bicycle agent, which rode in circles collecting "moving towards the goal" reward.
- **Shaping only speeds learning when it carries information about the optimal values.**
  - Gupta et al. (2022) prove gains when the shaping roughly matches the true values.
  - They find that misleading shaping on a narrow corridor slows learning a lot.

**What the authors' shaping actually is** (read from their code):
- **Distance:** 0.1 × (distance before − distance after). This is potential-based with γ = 1. But the distance ignores walls, and the potential is not reset at the end.
- **Doors:** +0.2 when a door opens, −0.2 when it closes. This is potential-based too.
- **Key pickup:** +0.2, once per object per episode (never taken back).
- **Lava:** −1 for dying in lava.

So their shaping is *nearly* potential-based, but with the wrong discount (agents train with γ = 0.99) and without the end-of-episode reset.

**One cause already ruled out (computed today):** we solved every shaped DoorKey-6x6 and LavaCrossing MDP exactly, with γ = 1 and γ = 0.99. In every case the optimal policy still goes to the goal (`results/shaping_why/optimal_policy_check.txt`). So DQN getting stuck on a bonus is **not** because the shaped task rewards stopping. It is a **learning problem**: DQN finds a local optimum that the best policy would not choose.

*Tests to add:*

1. **What DQN does.** From the training logs:
   - which bonuses it collects;
   - whether it ever reached the goal before getting stuck;
   - how the share of goal-reaching episodes changes as ε decays.
2. **Why H barely moves.** Find the state that sets H's value (its smallest gap) with and without shaping. H is built on random play, and random play rarely collects the key-and-door bonuses, so H may be nearly blind to them. This would explain the theory side.
3. **Mechanism test: potential-based vs authors' shaping.** Same bonuses, but potential-based for γ = 0.99, with Φ = 0 at the end. If DQN stops getting stuck, the non-potential part of the bonus is the cause.
4. **New shaping kinds**, each built exactly so H can be computed, then trained with PPO and DQN. Chosen because they are standard and each tests a different idea:

   | Shaping kind | Why include it | What H should do |
   |---|---|---|
   | Potential-based, true distance (walls counted) | the textbook "good" shaping | lower H |
   | Potential-based, straight-line distance (walls ignored) | misleading but policy-safe | maybe higher H |
   | Step penalty (−0.01 per step) | MiniGrid's own default rewards are time-discounted | little change |
   | Noisy potential (true distance + noise) | how shaping quality matters (Gupta et al.) | between the two |

5. **An extension of our exact H** to rewards that are not 0/1, so that shaped MDPs get an exact value too, not only the authors' bound.

### Claim 4: Our own effective horizon

*Enough?* Yes for MiniGrid and the toy MDPs. Two "why"s to add:

- (i) Why the tie rule changes H. With few rollouts, all actions often score 0. "Lowest index wins" then always picks the same action, which can be good or bad depending on the game.
- (ii) Why the authors' bound is looser on some MDPs than others. Measure which part of their Appendix C bound causes most of the slack.

## 3. What to change in how we report

- **One page per claim** in the report, with the parts you asked for: claim, why chosen, how it can be tested, what we did and why, results, conclusion and why it happened, next steps.
- **Every comparison gets a 95% CI** (bootstrap over MDPs, clustered by game). Shaping results get CIs over seeds. A short "how big would the test need to be" note goes wherever a CI includes 0.
- **Reproduced vs beyond-original results kept apart.**
- **"Discrepancies and their causes" as a separate section**, listing the success rule, the tie rule, the dataset version and the 2M cap, each with the test we ran.
- **"Communication with the authors" and "easy / difficult" paragraphs.**

## Sources

- [ReScience C report: Numerical influence of ReLU′(0) (MLRC 2022)](https://openreview.net/pdf?id=YAWQTQZVoA)
- [ReScience C report: Pure Noise to the Rescue of Insufficient Data (MLRC 2022)](https://openreview.net/pdf?id=ErBe4MnsVD)
- [ReScience C report: If you like Shapley, then you'll love the core (MLRC 2022)](https://openreview.net/pdf?id=vWzZQAahuW)
- [ReScience C report: Compositional generalization in semantic parsing (MLRC 2022)](https://openreview.net/pdf?id=MF9uv95psps)
- [ReScience submission: RL path planning with a reward-function strategy](https://github.com/ReScience/submissions/issues/124)
- [rliable: reliable evaluation in RL (Agarwal et al.), summary](https://aihub.org/2022/01/19/rliable-towards-reliable-evaluation-and-reporting-in-reinforcement-learning/)
- [Patterson et al., Empirical Design in Reinforcement Learning](https://arxiv.org/abs/2304.01315)
- [Grzes 2017, Reward shaping in episodic RL](https://www.cs.kent.ac.uk/people/staff/mg483/documents/grzes17goals-in-pbrs.pdf)
- [Reward-shaping lecture notes: Ng et al. 1999 theorem, Randløv & Alstrøm bicycle](https://teach.cs.toronto.edu/~csc2542h/fall/material/csc2542f16_reward_shaping.pdf)
- [Gupta et al. 2022, Unpacking Reward Shaping](https://arxiv.org/pdf/2210.09579)
- [Laidlaw et al., The Effective Horizon Explains Deep RL Performance in Stochastic Environments (follow-up paper)](https://arxiv.org/html/2312.08369v2)
- [MLRC 2026 call (NeurIPS reproducibility track, reviewed by TMLR)](https://neurips.cc/Conferences/2026/CallForReproducibility)
