# Start here: Effective Horizon reproduction (UZH RL course, Autumn 2026)

*The entry point for anyone, or any new Claude conversation, joining the project. Last updated 20 Nov 2026. State: all experiments done; reporting, README, figures and poster left.*

## 1. What this project is

- **Course:** a group reproducibility study, MLRC style, for the UZH Reinforcement Learning course. The brief is in `RL_Reproducibility_Project.pdf`.
  - Deliverables: reproducible code package, final report, poster for the session on **15 Dec 2026**.
  - Partial reproduction and well-defined failures count as valid outcomes.
- **Group:** Vishaak Prabakar, Harjot Singh, Arjun Roy, Andrea Fraschetti.
- **Paper:** Laidlaw, Russell, Dragan, *Bridging RL Theory and Practice with the Effective Horizon* (NeurIPS 2023; we use arXiv v3, Jan 2024). The PDF is in this project.
- **Authors' code:** `cassidylaidlaw/effective-horizon` at commit `1a83eb7`.
- **Data:** BRIDGE v1.1.1 on Zenodo.
- **Our code:** GitHub `vunderscore/effective-horizon-reproduction`, branch `claude/initial-code-check`. Nothing is merged to `main` yet, by choice.
  - The code is **not** in this project; the notes below describe everything it does.
  - Every number in the notes is produced by a script named next to it.
- **Live report draft:** the Claude Doc "Effective Horizon Reproduction: Report Draft" (https://claude.ai/artifact/QhmpxSzkjygnmGS7dN27HJ).
  - A snapshot is in this project as `claude/report_draft.md`. The live doc wins if they differ.

## 2. The paper in one paragraph

Deep RL often works on tasks where worst-case theory says it should be hopeless. The paper's explanation is a single number per task, the **effective horizon H**:
- Imagine a very simple planner, **GORP** (greedy over random policy). At each step it tries every sequence of the next k actions, scores each with m random rollouts to the end of the episode, and takes the best first action.
- **H = min over k of (k + log_A m_k)**, where m_k is the number of rollouts GORP needs to succeed with probability ≥ 1/2.
- GORP then needs about **T²A^H** environment steps (T = horizon, A = number of actions).

The paper claims this number also predicts how many steps PPO and DQN need, better than four earlier bounds (Table 2). It also claims it predicts whether a reward-shaping bonus helps (Table 3a).

To test this, the authors built **BRIDGE**: 155 deterministic tasks (67 Atari, 55 Procgen, 33 MiniGrid), each stored as a full table of states and transitions so that H can be computed exactly. They trained PPO and DQN on all of them. A key observation: on about two thirds of the tasks, acting greedily on the *random policy's* Q-values is already optimal ("1-QVI-solvable", k_min = 1).

## 3. Glossary (the terms used everywhere)

| Term | Meaning |
|---|---|
| Sample complexity | Environment steps until a training run first counts as "solved". Reported as the median over 5 seeds, then the minimum over 2 hyperparameter settings (as in the paper). `inf` / "not by 2M" = the median seed never solved it |
| H, effective horizon | See above. Lower = easier. ∞ = GORP with k = 1 never becomes reliable, at any number of rollouts |
| k_min, k-QVI-solvable | Smallest look-ahead k for which acting greedily on the random policy's k-step Q-values is optimal |
| EPW | Effective planning window: how far ahead you must plan with *exact* values to act optimally. An earlier bound, T²A^EPW |
| Other bounds | Worst case (A^T), covering length, UCB (S·A·T). The paper's Table 2 compares H against these and EPW |
| 1/P | 1 / P(a uniformly random episode gets the optimal return): our "random-player count" baseline. Not in the paper |
| R1–R8 | Our "solved" rules, scored from fully logged runs. R1 = first optimal greedy evaluation; R2 = >50% of an iteration's training episodes optimal; **R3 = the released code's rule (median of the last 100 training episodes is optimal)**; R4 = 3 optimal evaluations in a row; R6 = min(R1, R2) = the paper's text; R7 = R1 checked every 10k steps; R8 = min(R3, R7) = the full released code. R3 is our default |
| Spearman, AUROC, median ratio | Table 2's metrics: rank correlation of bound vs steps (solved tasks only); how well the bound separates solved from unsolved; typical bound/actual ratio |
| Bootstrap interval | Redraw the data with replacement 2,000 times and recompute. The middle 95% is the interval. For tasks, we redraw whole games (game-clustered); for seeds, we redraw the 5 seeds of every run |
| PBRS | Potential-based reward shaping: bonus = Φ(next state) − Φ(state), with Φ reset to 0 when the episode ends. It cannot change the best policy (Ng et al. 1999) |
| Three sources | (1) the paper's Table G.4; (2) the dataset's `summary.csv`; (3) our reruns of the released code. They disagree, mainly for DQN |

## 4. Our four claims and verdicts

| # | Claim we test | Verdict | Main note |
|---|---|---|---|
| 1 | Tables 1 and 2 reproduce | **Reproduced.** Our metric code gives the tables exactly from Table G.4; the authors' Julia code matches their saved outputs; our 240 reruns match the paper (1.00× PPO, 1.03× DQN). The dataset's DQN numbers are ~8× higher (cause unknown) | `reruns_table2.md`, `dataset_comparison.md`, `code_check_step1.md` |
| 2 | "H beats earlier bounds" survives other "solved" rules and evaluation choices | **Holds in direction, not significant.** H is best under all 7 rules (lead over EPW +0.10 to +0.15), but 95% intervals include 0 with 12 tasks. The power estimate shows that is expected: even the paper needs ~all 155 tasks. The paper's tables use the code's rule (R8), not the rule its text describes (R6) | `reruns_table2.md`, `zero_compute_checks.md`, `uncertainty.md` |
| 3 | H predicts the effect of reward shaping | **Not supported.** Scaling the authors' bonus: H gets the direction wrong for both algorithms on both games. Five kinds of bonus: H right in 7 of 20 cases (EPW 5, 1/P 5; intervals overlap). H's "impossible" fails because random play is misleading (LavaCrossing). DQN's failures come from its own learning (flat values; stuck near bumpy bonuses) | `shaping_dose_response.md`, `why_findings.md`, `uncertainty.md` |
| 4 | H predicts difficulty on tasks we built ourselves (changed from "independent H implementation" on 16 Nov) | **Partly supported.** H beats EPW on delayed rewards (the paper's Figure 2 argument, trained for the first time) and beats 1/P on frequent rewards (coins). But its "impossible" for decoy tasks is wrong, it overstates effect sizes by orders of magnitude, and over all 18 tasks 1/P ranks difficulty best | `custom_envs.md`, `own_effective_horizon.md`, `uncertainty.md` |

## 5. Where to find what

| Doc | What it covers |
|---|---|
| `claude/report_draft.md` | The whole study written up, claim by claim (snapshot of the live report) |
| `claude/claims_and_controls.md` | The paper's claims, our four claims, success rules, control variables, why Claim 4 changed |
| `claude/code_check_step1.md` | Setting up and checking the authors' code; deviations log D1–D11 |
| `claude/dataset_comparison.md` | Paper vs dataset numbers |
| `claude/zero_compute_checks.md` | Table 2 robustness without new runs (bootstrap, per benchmark, 1/P baseline); Table 3a |
| `claude/pilot_doorkey8x8.md` | Timing pilot for the reruns |
| `claude/reruns_table2.md` | The 240 reruns: Claims 1 and 2 under rules R1–R8 |
| `claude/shaping_dose_response.md` | Claim 3: bonus strength and the four other bonus kinds |
| `claude/why_findings.md` | The "why" behind results: random baseline, DQN getting stuck, the bumps test |
| `claude/own_effective_horizon.md` | Our own H implementation (the old Claim 4, now the check on H) |
| `claude/custom_envs.md` | Claim 4: our 18 tasks, predictions, results, toy shortcut, trap-distance test |
| `claude/uncertainty.md` | Seed intervals for Claims 3 and 4; power estimate for Claim 2 |
| `claude/methods_review.md` | How good reproductions are written (MLRC / ReScience) and our gap check |
| `claude/progress_log.md` | Dated record of every step |

## 6. Mistakes we found and fixed (worth knowing, and reported)

- **State-lookup bugs (14 Nov):** the shaping-kind bonus was looked up by a hash that differed between Windows and Linux, and numpy cut off keys ending in a zero byte. 118 runs were redone, and an exhaustive check now confirms the bonus matches the tables.
- **Toy-task shortcut (19 Nov):** in the Figure 2 toys, the correct action was always action 0, so a network could learn "press 0" everywhere. The toys were rebuilt with shuffled labels (theory unchanged) and rerun. The original runs are kept as evidence of the shortcut.
- **Crashed runs counted as finished:** fixed in the trainer and scorer. A batch script also misreported one exit code; that is fixed too.

## 7. What is left

1. README / reproducibility package (one command per result, raw-data backup). In progress.
2. TA check-in with the report draft. Possible changes follow.
3. Figures, final report, poster (15 Dec). Group Q&A preparation.
4. Optional: email the authors about the dataset's PPO/DQN columns, the GORP tie rule and the "solved" rule.
