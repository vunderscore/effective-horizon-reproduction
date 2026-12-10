# Claim 4: our own effective-horizon implementation, and the Figure 2 toy MDPs

*10 Nov 2026. Code: `analysis/own_effective_horizon.py`, `analysis/own_eh_vs_gorp_runs.py`, `analysis/own_eh_table2.py`, `analysis/figure2_synthetic.py` (+ `run_figure2_julia.sh`). Outputs: `results/own_effective_horizon/`, `results/figure2_synthetic/`.*

We wrote the effective horizon from the paper's definitions. Our code shares only the input game files with the authors' Julia code.

## Results first

1. **The simple quantities match the authors exactly.**
   - k_min (k-QVI-solvability) and EPW are identical for all 23 MiniGrid MDPs we have (14 base, 9 shaped).
   - They are also identical for all 24 toy MDPs.
2. **We can compute the true H_1 exactly, and the authors' number is a safe upper bound on it.**
   - In base MiniGrid every random-rollout return is 0 or 1. So GORP's choice probabilities, and its chance of failing, can be computed exactly.
   - On all 14 base MDPs, our exact H_1 is below the authors' value. The gap is 0.6–2.0, median 1.2.
   - In rollouts that is 2–13× more than needed (median 7.7×). The paper calls its numbers bounds, so this is expected, but now we know how loose they are.
3. **Our exact calculation predicts the authors' real GORP runs.**
   - The dataset includes 101 actual GORP runs per MDP at one fixed m. The observed success rate matches our computed success probability in 12 of 14 MDPs (|z| < 2), with a mean difference of 0.04. Example: DoorKey-8x8, 32% observed vs 30% computed.
   - The match needs one detail: the authors' GORP breaks ties by taking the lowest action index (Julia's `findmax`). The paper does not say how ties are broken.
   - With uniform random ties, only 9 of 14 match. The tie rule changes H_1 by more than 0.1 in 9 of 14 MDPs (e.g. Empty-8x8: 1.0 vs 2.0).
4. **A tighter H does not predict PPO/DQN better.** On the 12 rerun MDPs, Spearman correlations are:

   | H version | PPO (paper) | DQN (paper) | PPO (our reruns) | DQN (our reruns) | GORP (paper) |
   |---|---|---|---|---|---|
   | Authors' bound | 0.93 | 0.92 | 0.87 | 0.94 | 0.97 |
   | Our exact H_1 | 0.91 | 0.93 | 0.81 | 0.91 | **1.00** |

   - Exact H ranks GORP perfectly and predicts GORP's actual cost within 1.2× (median), against 7× for the bound.
   - For PPO and DQN, the bound's looseness does not matter: it is roughly the same factor on every MDP.
5. **The closed-form Theorem 5.4 bound is very loose:** H ≤ 12–34, where the true H_1 is 1–6.4. This is why the paper uses the numerical bound of Appendix C.
6. **Figure 2 toy MDPs behave as the paper says.**
   - Same structure throughout: one correct action per step, any other action leaves the path for good. Built for A = 2 and A = 4, horizon T = 5–20.

   | A = 2 | T = 5 | T = 10 | T = 15 | T = 20 |
   |---|---|---|---|---|
   | (a) sparse: exact H_1 / EPW | 3.8 / 5 | 8.9 / 10 | 13.9 / 15 | 18.9 / 20 |
   | (b) dense: exact H_1 / EPW | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
   | (c) delayed: exact H_1 / EPW | 1 / 5 | 1 / 10 | 1 / 15 | 1 / 20 |
   | Authors' H bound, (b) and (c) | 3.0 | 4.6 | 5.5 | 6.0 |

   - Sparse rewards: H grows with T.
   - Dense or delayed rewards: H stays at 1.
   - Delayed rewards: EPW equals T while H stays 1. This is the paper's argument for H over EPW.
   - The authors' bound is loose on (b) and (c): it grows slowly with T while the truth is 1.
   - A = 4 gives the same picture (see `results/figure2_synthetic/output.txt`).

## How the exact H_1 works

- With 0/1 returns, GORP's estimate for action a with m rollouts is Binomial(m, q_a)/m, where q_a = the random policy's Q-value. So P(GORP picks a) can be computed exactly, by summing over the binomial outcomes and treating ties explicitly.
- P_m(E) (some chosen action is not optimal) then follows from the recursion in Appendix C, eqs. (16)–(17). It runs over all states reachable by optimal actions.
- We search for the smallest m with P_m(E) < 1/2 (relative precision 1%, as in Appendix C). H_1 = 1 + log_A m.
- Checked against brute-force simulation of the choice probabilities.
- Limits:
  - Only k = 1.
  - Only MDPs with 0/1 returns. That excludes shaped MDPs and Atari/Procgen.
  - For the dense and delayed toy MDPs we sample the choice probabilities instead, from the exact return distributions; there H_1 = 1 is clear-cut.
