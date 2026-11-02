# Claims we test and the control variables that matter

*2 Nov 2026. Basis for the proposal. Priority order: if time runs short, drop Claim 4 first, then shrink Claim 3 to the reanalysis.*

## Claims

| # | Paper claim | Where | How we test it | Cost |
|---|---|---|---|---|
| 1 | ~2/3 of MDPs are 1-QVI-solvable; T²A^H predicts PPO/DQN sample complexity better than prior bounds | Tables 1, 2, G.3, G.4 | Recompute from paper, dataset, our reruns of the released code on 12 MiniGrid MDPs | Mostly done; reruns shared with Claim 2 |
| 2 | Same Table 2 conclusion | Table 2 | Stress test: (a) other success rules R1–R5, computed from one set of fully logged runs; (b) evaluation choices: naive features, per benchmark, game-clustered bootstrap (**2b done**, see `zero_compute_checks.md`) | 40–70 CPU-h |
| 3 | H predicts the effect of reward shaping | Table 3a, App. E.3 | Reanalysis (**done**) + dose-response: scale the potential c ∈ {0.5, 1, 2, −1} on DoorKey-6x6, DoorKey-8x8, LavaCrossingS9N1; test the timeout convention | 35–50 CPU-h |
| 4 | H stays small under delayed rewards while EPW grows to T | Sec. 5.1, Thm. 5.4, B.4, App. C | Own implementation of Q^rand, k-QVI, EPW, GORP; synthetic sparse / dense / delayed chain MDPs | < 5 CPU-h, ~1 week of work |

Stretch: the one-hot-observation test of the paper's generalisation explanation for Pong₃₀ (App. G.1).

### Success rules for Claim 2a

| Rule | Definition | Source |
|---|---|---|
| R1 eval-first-hit | First greedy evaluation (argmax / ε = 0) with optimal return | Paper, App. F |
| R2 train-half | > 50% of training episodes in an iteration optimal | Paper, App. F fallback |
| R3 code rule | Median of the last 100 training episodes optimal, checked after 100 episodes | Released code (`LogMedianRewardCallback`) |
| R4 sustained | Greedy evaluation optimal at 3 consecutive evaluations | Closest to the paper's definition of N |
| R5 learning-adjusted | R1–R4 with MDPs flagged where a random policy succeeds ≥ 50% | Removes successes before learning |

### Rerun set (Claims 1 and 2a)

Empty-5x5, MultiRoom-N2-S4, Empty-8x8, LavaGaps6, DoorKey-5x5, SimpleCrossingS9N1, KeyCorridorS3R1, Unlock, ObstructedMaze-1Dl, FourRooms, DoorKey-8x8, Empty-16x16 (H from 1.6 to 7.9; one floor case, one PPO failure; all paper values ≤ ~1M steps).

## Control variables

Hold fixed, log per run, report deviations.

| Variable | Paper | Our choice | Why it matters |
|---|---|---|---|
| Success rule | Greedy eval or > 50% of training episodes | Log all; report R1–R5 | Moves sample complexity 5–20× at the easy end |
| Eval frequency / mode | Unstated; argmax / ε = 0 | Every 1k steps, 1 deterministic episode | The code's 10k interval sets a floor |
| Budget | 5M | 2M cap, continue 200k past first success; censored above | An unsolved 5M run costs ~80 min |
| DQN ε schedule | Decay over 500k or 5M steps | Absolute steps, not a fraction of our cap | A lower cap silently speeds up decay |
| Seeds | 5 | 5 for anything in a statistic | Pilot used 3 |
| Hyperparameter settings | PPO n_steps {128, 1280}; DQN expl. fraction {0.1, 1}; min over settings | Both | The min is optimistic; one setting biases us up |
| Seed aggregation | Median | Median; unsolved counts as above the cap | Defines "unsolved" |
| γ | Theory 1; MiniGrid training 0.99 | Same; noted | Theory and training optimise different objectives |
| PPO / DQN hyperparameters | Tables 6, 7 | Repo; DQN lr 1e-4 | Table 7 lists 1e-4 and 1e-3 |
| Observation | SB3 MLP on MiniGrid | Same; record which observation the wrapper gives | Partial view is non-Markov; H assumes full state |
| Optimal return | Table G.5 | Dataset value, tolerance 1e-6 | Exact float equality is fragile |
| Exploration policy for H | Uniform | Uniform | Defines Q¹ and so H |
| H value | G.3 and G.4 disagree on 16 MDPs | Dataset (= G.3); flag the 16 | Changes correlations |
| Bound variant | Appendix C | Same; Thm. 5.4 only in Claim 4 | Thm. 5.4 needs rewards ≥ 0 |
| Shaping terminal potential | Unstated | Check code; test Φ = 0 at episode end | Can change the optimal policy with a finite horizon |
| Software | Unpinned | See `setup/requirements-frozen.txt` | Likely one cause of the three-source disagreement |
