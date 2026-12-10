# START HERE: Effective Horizon reproduction (UZH RL course, Autumn 2026)

*Entry point for anyone, or any new Claude conversation, joining the project. Last updated 10 Dec 2026.*

**State:** all experiments are finished (about 1,830 training runs), and the coding part is closed. What is left: clean up the repo, make the poster (session on **15 Dec 2026**), write the final report, and prepare the group to present.

## 1. The project in five lines

- **Course:** a group reproducibility study, MLRC style, for the UZH Reinforcement Learning course. The brief is in `RL_Reproducibility_Project.pdf`. Partial reproduction and well-explained failures count as valid outcomes.
- **Group:** Vishaak Prabakar (lead), Harjot Singh, Arjun Roy, Andrea Fraschetti.
- **Paper:** Laidlaw, Russell, Dragan, *Bridging RL Theory and Practice with the Effective Horizon* (NeurIPS 2023; arXiv v3, Jan 2024). The PDF is in this project.
- **Code:** GitHub `vunderscore/effective-horizon-reproduction`. The work is on branch `claude/initial-code-check`; it will be cleaned up and moved to `main`. The authors' code is `cassidylaidlaw/effective-horizon` (commit `1a83eb7`); their data is BRIDGE v1.1.1 on Zenodo.
- **AI use:** we used Claude (Anthropic) as a coding and writing assistant throughout. This must be disclosed in the repo and the report.

## 2. The paper in one paragraph

Deep RL often works on tasks where worst-case theory says it should be hopeless. The paper's explanation is one number per task, the **effective horizon H**:
- **The planner behind it.** Imagine a very simple planner, **GORP**. At each step it tries every sequence of the next k actions, scores each one by playing m random games to the end, and takes the best first action.
- **The number.** H = k + log_A(m), for the cheapest k and m that work; A is the number of actions. Lower H means an easier task. The predicted training cost is T²·A^H steps, where T is the episode length.

The paper's claims:
- **Table 2:** H predicts how many steps PPO and DQN need better than four earlier bounds.
- **Table 3a:** H predicts whether a reward-shaping bonus helps.
- **Data:** the authors built **BRIDGE**, 155 tasks (Atari, Procgen, MiniGrid) small enough to list every state in a table.

## 3. Our four claims and verdicts (current)

| # | What we tested | Verdict | Key numbers |
|---|---|---|---|
| 1 | The paper's Tables 1–2 can be regenerated | **Reproduced** | Our metric code recomputes both tables exactly from the paper's own per-task numbers. 240 reruns match the paper: 1.00× PPO, 1.03× DQN. The published dataset's DQN numbers are about 8× off, cause unknown |
| 2 | "H beats earlier bounds" survives other "solved" rules | **Holds in direction, not significant** | H is best under all 7 rules, leading EPW by +0.10 to +0.15 Spearman. Every interval includes 0 with 12 tasks. A power check shows even all 33 MiniGrid tasks could not make it significant |
| 3 | H predicts what a reward bonus does | **Partly supported** (changed 5 Dec, after set A) | Two games we varied ourselves: H gets the direction wrong. The authors' own bonuses on 14 games (600 runs): H gets the direction right most often (PPO 18/32, DQN 15/32; EPW 12/7, 1/P 11/5), but its ranking is not significant (PPO 0.37) and "no change" sizes effects better. DQN gets stuck on every key-pickup bonus (11/12 pairs) |
| 4 | H predicts difficulty on tasks we built (corridors, the paper's Figure 2 toys) | **Partly supported** | H beats EPW on delayed rewards and beats 1/P on frequent rewards. It wrongly calls decoy tasks impossible, and it overstates effect sizes. Over the 18 tasks, 1/P ranks difficulty best (+0.92 vs H +0.16, PPO) |

**One-sentence story:** the paper's numbers reproduce, but its main idea holds only in a weaker form. H points the right way more often than older measures, yet it is fooled when random play is misleading, cannot see learner-specific failures (DQN), and on MiniGrid is almost the same as "how often a random player wins" (1/P).

## 4. Glossary

| Term | Meaning |
|---|---|
| Sample complexity | Environment steps until a run counts as "solved". Median over 5 seeds, then the best of 2 hyperparameter settings (as in the paper). "Not solved" = not within our 2M-step cap |
| H / EPW / 1/P | The three predictors we compare. H = the paper's measure; EPW = the best earlier bound (look-ahead window with exact values); 1/P = 1 / chance that a fully random game scores the best possible return (our simple baseline, not in the paper) |
| k_min, "1-QVI-solvable" | Smallest look-ahead at which acting greedily on random-play values is optimal; k = 1 holds for about two thirds of BRIDGE |
| Rules R1–R8 | Different "solved" tests scored from the same logged runs. R3 = the released code's rule (median of the last 100 training games optimal) and our default |
| Shaping / PBRS | Extra bonus rewards that hint at the goal. Potential-based shaping (PBRS) cannot change the best behaviour |
| Set A | The 600 runs of the authors' own shaped MiniGrid tasks (Claim 3, 5 Dec). Set B (Atari on GPU) was dropped for lack of time |
| Spearman / interval | Rank agreement (1 = same order). 95% intervals from resampling (by game, or by seed) |

## 5. Where to read what (reading order)

1. **This brief.**
2. **`claude/ta_report.md`**: the clearest, most current account, claim by claim (test → result → why → next test), with tables and a glossary. Snapshot of the Claude Doc "Effective Horizon Reproduction: What We Did, Step by Step" (https://claude.ai/artifact/Vkvnz1RufsvD7xLykHVxwB, the master copy).
3. **Findings sheet** (Claude Doc "Our Findings So Far", https://claude.ai/artifact/GXGvY5mgxVrhsUcup3Qfwq): 12 findings, each with what was found, how, and what it means. Titles:
   1. The paper's tables reproduce.
   2. The dataset's DQN numbers are about 8× off.
   3. The paper's text and code use different "solved" rules.
   4. The "solved" rule matters hugely on easy tasks.
   5. H beats older bounds, but only by a little.
   6. On MiniGrid, H ≈ "how often a random player wins".
   7. H predicts which way a bonus moves training, not by how much.
   8. H is fooled when random play is misleading.
   9. The paper's Figure 2 argument holds in real training.
   10. H ranks better than it sizes.
   11. Some failures come from the learner (DQN).
   12. Published H values are loose, and an unstated tie rule changes them.
   - Bonus lesson: the toy-task shortcut.
4. **Detail notes, when you need the evidence behind a number:**

| Doc | Covers |
|---|---|
| `claude/claims_and_controls.md` | The claims, "solved" rules, control variables, why Claim 4 changed |
| `claude/code_check_step1.md` | Setting up and checking the authors' code; deviations D1–D11 |
| `claude/dataset_comparison.md` | Paper vs dataset numbers |
| `claude/zero_compute_checks.md` | Table 2 robustness without new runs; the 1/P baseline |
| `claude/reruns_table2.md` | The 240 reruns (Claims 1–2) |
| `claude/shaping_dose_response.md` | Claim 3: bonus strength and bonus kinds |
| `claude/table3a_reruns.md` | Claim 3, set A: the authors' bonuses on 14 games |
| `claude/why_findings.md` | The "why" behind results (DQN getting stuck, the bumps test) |
| `claude/custom_envs.md` | Claim 4: our 18 tasks, toy shortcut, trap distance |
| `claude/own_effective_horizon.md` | Our own H implementation |
| `claude/uncertainty.md` | Seed intervals; power for Claim 2 |
| `claude/methods_review.md` | How good reproductions are written (MLRC / ReScience) |
| `claude/progress_log.md` | Dated record of every step |

5. **Historical, do not use as current:**
   - `claude/report_draft.md` (20 Nov long report; Claim 3 verdict there is outdated);
   - `claude/README.md` (repo README of 20 Nov; the repo's own README will be the current one);
   - `claude/handover_2026-11-28.md` and `claude/snapshot_2026-11-28.md` (internal hand-over).

## 6. Mistakes we found and fixed (worth telling, they show care)

- **State-lookup bugs (14 Nov):** the shaping bonus was looked up by a hash that differed between Windows and Linux. 118 runs were redone, and an exhaustive check was added.
- **Toy-task shortcut (19 Nov):** the correct action was always action 0, so a network could "solve" a task a random player wins once in 10¹² games. We rebuilt the toys with shuffled labels and reran them.
- **Crashed runs counted as finished:** fixed. A misreported job status was fixed too.

## 7. What is left

1. **Repo clean-up** (in the main project conversation): structure, README, AI-use statement, then a clean history on `main`.
2. **Poster (15 Dec) and final report:** in their own conversation. The course gives templates and instructions; the user will share them.
3. **Understanding and presentation practice:** in their own conversation. Intuition first, then poster Q&A rehearsal for the whole group.
4. Optional: email the authors about the dataset's DQN numbers, the "solved" rule and the GORP tie rule.
