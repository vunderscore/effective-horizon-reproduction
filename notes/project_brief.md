# Project brief: Effective Horizon reproduction (UZH RL course, Autumn 2026)

*Briefing for anyone (or any new Claude conversation) joining the project. Last updated 2 Nov 2026.*

## Course setup

- Group reproducibility project, MLRC-style (see `RL_Reproducibility_Project.pdf`). Study 1–3 central claims through reproduction, a generalization/stress test, or a theory check. Partial reproduction and well-defined failures are valid outcomes. Report uncertainty and document every deviation.
- Deliverables: proposal (requested by TA now), scope (later), reproducible code package, report, poster (session 15 Dec 2026).
- Group repo: `vunderscore/effective-horizon-reproduction` (GitHub). Compute: CPU workspace; RenkuLab available on request.

## The paper

Laidlaw, Russell, Dragan. *Bridging RL Theory and Practice with the Effective Horizon.* NeurIPS 2023 (our PDF is arXiv v3, Jan 2024). Code: `cassidylaidlaw/effective-horizon` (tested at commit `1a83eb7`). Data: BRIDGE on Zenodo.

- **BRIDGE:** 155 deterministic MDPs (67 Atari, 55 Procgen, 33 MiniGrid) with full tabular representations, so bounds can be computed exactly.
- **Key observation:** in about 2/3 of MDPs, acting greedily on the *random policy's* Q-function is optimal ("1-QVI-solvable").
- **GORP (Greedy Over Random Policy):** at each timestep, try all k-step action sequences, evaluate each with m random rollouts, and pick the best first action.
- **Effective horizon** H = min_k (k + log_A m_k); GORP's sample complexity is T²A^H. Theorem 5.4 bounds H via Q-value gaps; Appendix C gives tighter numerical bounds.
- **Experiments:** PPO and DQN (Stable-Baselines3, 5M steps, 5 seeds, 2 hyperparameter settings) on every MDP. Empirical sample complexity = steps until an optimal policy is first found (median over seeds, min over settings).

## The paper's testable claims

| # | Claim | Where |
|---|---|---|
| C1 | About 2/3 of MDPs are 1-QVI-solvable; more common where PPO succeeds | Table 1, Fig. 6 |
| C2 | Effective-horizon bounds predict PPO/DQN sample complexity better than worst-case, covering length, EPW and UCB bounds (Spearman, median ratio, AUROC, accuracy) | Table 2 |
| C3 | H predicts how reward shaping changes difficulty | Table 3a |
| C4 | H predicts the effect of a pre-trained exploration policy | Table 3b |
| C5 | GORP is competitive with PPO/DQN on full-length Atari | Fig. 3 |
| C6 | Theory: GORP cost T²A^H, Theorem 5.4, goal-MDP bound | Sec. 5, App. B |
| C7 | H can't capture generalization (Pong-30 example) | App. G.1 |

C4 and C5 were judged too expensive or too much plumbing. Ideas from an earlier brainstorm:
1. Recompute and stress-test Table 2: per-benchmark, against simple features (T, A, S), censoring, bootstrap CIs.
2. Re-run PPO/DQN on a subset: seeds, γ = 1 vs 0.99, other algorithms.
3. New tabular MDPs.
4. Figure 2 synthetic MDPs (sparse, dense, delayed).
5. Reward-shaping stress test (misleading or scaled potentials).
6. Generalization gap.

## What we have done (details in `claude/code_check_step1.md` and `claude/dataset_comparison.md`)

1. **Code check.** The authors' MDP analysis (`analyze_mdp.jl`, `compute_gorp_bounds.jl`) reproduces their saved outputs **exactly** on 3 MDPs, and GORP behaves as the theory predicts. A PPO/DQN rerun on MiniGrid KeyCorridorS3R1 (3 seeds) gives 236k / 128k steps against the paper's 331k / 172k.
2. **Success detection in the released code.** Training stops when the median return of the last 100 *training* episodes is optimal, checked only after 100 episodes; evaluation runs every 10k steps. On easy MDPs, the measured sample complexity is just "steps to collect 100 episodes". On Empty-5x5 we measure about 5,300, against the paper's 1,020 (PPO) and 232 (DQN). The paper describes a different rule ("more than half of training episodes during an iteration").
3. **Paper vs. dataset.** Our own implementation of the Table 1/2 metrics reproduces the paper's tables **exactly** from the paper's Table G.4 numbers.
   - GORP results are identical between paper and dataset.
   - The dataset's DQN numbers are about 6.7× higher than the paper's (19 MDPs flip to unsolved); PPO is about 1.9× apart with no direction.
   - On the dataset's numbers, H still clearly beats EPW for PPO (Spearman diff 95% CI [0.05, 0.25]), but **not for DQN** ([−0.09, 0.12]).
   - The paper's Tables G.3 and G.4 disagree on the H bound for 16 MDPs.
4. **Three sources of PPO/DQN numbers disagree** (paper, dataset, our rerun of the released code). The likely cause is differing success-detection procedures.

## Current leading candidate claim

**"The conclusions of Table 2 (C2) are robust to how empirical sample complexity is measured."** Test in layers:
- (a) no compute: recompute Table 2 per source and under floor/censoring treatments (partly done);
- (b) small compute: rerun PPO/DQN on 10–15 MiniGrid MDPs with alternative success rules;
- (c) conclude how much of the evidence depends on the measurement choice.

An extension (e.g., Figure 2 synthetic MDPs, reward-shaping stress test, new tabular MDPs) is still to be chosen. Step 2, a table of the paper's control variables (T, A, γ, k, m, frameskip, horizon, exploration policy, shaping, budget, seeds, success rule, …), is not done yet.

## Constraints

- About 6 weeks to the poster.
- CPU only; PPO/DQN runs on MiniGrid take 3–7 min each (single thread).
- The full 18 GB MDP archive is not downloaded; `summary.csv` is in the repo.
- Proposal structure agreed:
  1. paper summary;
  2. claims;
  3. preliminary work;
  4. planned study per claim (method, what confirms / partially confirms / refutes);
  5. progression plan without dates;
  6. compute;
  7. risks.

## Update, 8 Nov 2026

- Logging trainer, scorer and cross-platform batch runner are built (`scripts/`).
- DoorKey-8x8 pilot done: 240 reruns need 60–100 CPU-hours.
- A 23-folder MiniGrid subset of the dataset is available for the shaping and own-H work.
- Running dated record: `notes/progress_log.md` (project doc `claude/progress_log.md`).
