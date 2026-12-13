# Overview

A short guide to the study and to the documents in this folder. For how to run things, see the [README](../README.md).

## The paper in one paragraph

Laidlaw, Russell and Dragan (*Bridging RL Theory and Practice with the Effective Horizon*, NeurIPS 2023) ask why deep RL often works on tasks where worst-case theory says it should be hopeless. Their answer is one number per task, the **effective horizon H**:
- **The planner behind it.** Imagine a very simple planner, **GORP**. At each step it tries every sequence of the next k actions, scores each one by playing m random games to the end, and takes the best first action.
- **The number.** H = k + log_A(m), for the cheapest k and m that work, where A is the number of actions. Lower H means an easier task. The predicted training cost is T²·A^H steps, where T is the episode length.

The paper's claims:
- **Table 2:** H predicts how many steps PPO and DQN need, better than four earlier bounds.
- **Table 3a:** H predicts whether a reward-shaping bonus helps.
- **Data:** to show this, the authors built **BRIDGE**, 155 tasks (Atari, Procgen, MiniGrid) small enough to list every state in a table.

## Our four claims and verdicts

| # | What we tested | Verdict | Key numbers |
|---|---|---|---|
| 1 | The paper's Tables 1–2 can be regenerated | **Reproduced** | Our metric code recomputes both tables exactly from the paper's own per-task numbers. 240 reruns match the paper: 1.00× PPO, 1.03× DQN. The published dataset's DQN numbers are 6.7× the paper's (98 tasks) and 8× our reruns (8 tasks), cause unknown |
| 2 | "H beats earlier bounds" survives other "solved" rules | **Holds in direction, not significant** | H is best under all 7 rules, leading EPW by +0.10 to +0.15 Spearman. Every interval includes 0 with 12 tasks. A power check shows even all 33 MiniGrid tasks could not make it significant |
| 3 | H predicts what a reward bonus does | **Partly supported** | Two games where we varied the bonus ourselves: H gets the direction wrong. The authors' own bonuses on 14 games (600 runs): H gets the direction right most often (PPO 18/32, DQN 15/32; EPW 12/7, 1/P 11/5), but its ranking is not significant (PPO 0.37) and "no change" sizes effects better. DQN gets stuck on key-pickup bonuses (11 of 12 pairs) |
| 4 | H predicts difficulty on tasks we built (corridors, the paper's Figure 2 toys) | **Partly supported** | H beats EPW on delayed rewards and beats 1/P on frequent rewards. It wrongly calls decoy tasks impossible, and it overstates effect sizes. Over the 18 tasks, 1/P ranks difficulty best (+0.92 vs H +0.16, PPO) |

**In one sentence:** the paper's numbers reproduce, but its main idea holds only in a weaker form. H points the right way more often than older measures, yet it is fooled when random play is misleading, cannot see learner-specific failures (DQN), and on MiniGrid is almost the same as "how often a random player wins".

## Glossary

| Term | Meaning |
|---|---|
| Sample complexity | Environment steps until a run counts as "solved". Median over 5 seeds, then the best of 2 hyperparameter settings (as in the paper). "Not solved" = not within our 2M-step cap |
| H / EPW / 1/P | The three predictors we compare. H = the paper's measure. EPW = the best earlier bound (look-ahead window with exact values). 1/P = 1 / chance that a fully random game scores the best possible return (our simple baseline, not in the paper) |
| k_min, "1-QVI-solvable" | Smallest look-ahead at which acting greedily on random-play values is optimal; k = 1 holds for about two thirds of BRIDGE |
| Rules R1–R8 | Different "solved" tests scored from the same logged runs. R3 = the released code's rule (median of the last 100 training games optimal) and our default |
| Shaping / PBRS | Extra bonus rewards that hint at the goal. Potential-based shaping (PBRS) cannot change the best behaviour |
| Set A | The 600 runs of the authors' own shaped MiniGrid tasks (Claim 3) |
| Spearman / interval | Rank agreement (1 = same order). 95% intervals come from resampling (by game, or by seed) |

## Reading order

1. **This overview.**
2. **[`report/interim_report.md`](../report/interim_report.md):** the whole study claim by claim (test → result → why → next test), with tables.
3. **Detail notes, for the evidence behind each number:**

| Document | Covers |
|---|---|
| [`claims_and_controls.md`](claims_and_controls.md) | The claims, "solved" rules, control variables, why Claim 4 changed |
| [`code_check.md`](code_check.md) | Setting up and checking the authors' code |
| [`dataset_comparison.md`](dataset_comparison.md) | Paper vs dataset numbers |
| [`zero_compute_checks.md`](zero_compute_checks.md) | Table 2 robustness without new runs; the 1/P baseline |
| [`pilot_doorkey8x8.md`](pilot_doorkey8x8.md) | Timing pilot for the reruns |
| [`claim1_2_reruns.md`](claim1_2_reruns.md) | The 240 reruns (Claims 1–2) |
| [`claim3_shaping_strength_and_kinds.md`](claim3_shaping_strength_and_kinds.md) | Claim 3: bonus strength and bonus kinds on two games |
| [`claim3_authors_bonuses.md`](claim3_authors_bonuses.md) | Claim 3, set A: the authors' bonuses on 14 games |
| [`why_findings.md`](why_findings.md) | The "why" behind results (DQN getting stuck, the bumps test) |
| [`claim4_custom_tasks.md`](claim4_custom_tasks.md) | Claim 4: our 18 tasks, the toy shortcut, decoy distance |
| [`own_effective_horizon.md`](own_effective_horizon.md) | Our independent H implementation |
| [`uncertainty.md`](uncertainty.md) | Seed intervals; power for Claim 2 |
| [`poster_check.md`](poster_check.md) | Check of the poster numbers (13 Dec); tests of Claim 3's direction lead and of H vs 1/P per benchmark |
| [`lab_notebook.md`](lab_notebook.md) | Dated record of every step and decision |

## Mistakes we found and fixed

- **State-lookup bugs (14 Nov):** the shaping bonus was looked up by a hash that differed between Windows and Linux. 118 runs were redone, and an exhaustive check was added.
- **Toy-task shortcut (19 Nov):** the correct action was always action 0, so a network could "solve" a task a random player wins once in 10¹² games. We rebuilt the toys with shuffled labels and reran them.
- **Crashed runs counted as finished:** fixed in the trainer and scorer. A batch script also misreported one exit status; fixed too.
