# Pilot: DoorKey-8x8, one PPO and one DQN run

*8 Nov 2026. Trainer: `scripts/train_logged.py` (seed 0; PPO n_steps 128; DQN ε decay over 500k steps; cap 2M; continue 200k after all rules fire; greedy eval every 1k steps). Scores: `scripts/score_runs.py results/pilot` → `results/pilot/scores.txt`. Machine: 2-core cloud VM, both runs in parallel, 1 thread each.*

## Result

| | R1 eval-first-hit | R2 train-half | R3 code rule | R4 sustained | Paper (G.4) | Dataset |
|---|---|---|---|---|---|---|
| PPO (n_steps 128) | never | never | never | never | 835,000 | unsolved |
| DQN (ε over 500k) | 375,000 | 371,000 | 377,102 | 408,000 | 723,000 | unsolved |

- **PPO never reached the goal.** It ran all 2M steps over 20,008 training episodes, none of them optimal. The paper's 835k may come from the other setting (n_steps 1280) or other seeds; one seed proves nothing either way.
- **DQN solved it at about 375k steps**, faster than the paper's 723k, while the dataset says it never does. On this harder MDP, all four rules agree within 10%. The rules only diverge on easy MDPs (see the Empty-5x5 smoke test, where PPO's R2/R3 fire at 2k–6k steps but R1 never fires within 60k).
- **After DQN's first success, its greedy policy was optimal in only 155 of 238 evaluations (65%).** "First success" and "has learned the task" are not the same thing, which is why R4 exists.

## Speed and compute estimate

| | Steps/s (2 runs sharing 2 cores) | Time to the 2M cap |
|---|---|---|
| PPO | 1,450 | 23 min |
| DQN | 645 | 52 min |

For the full rerun set (240 runs: 12 MDPs × 2 algorithms × 2 settings × 5 seeds):
- **Upper bound, every run hits the cap:** 120 × 23 min + 120 × 52 min ≈ **150 CPU-hours**.
- **Realistic:** most runs on these MDPs stop well before the cap (first success + 200k), so roughly **60–100 CPU-hours**. Runs that never succeed by R1 (e.g. PPO here) are what push it up, because the trainer waits for every rule.
- **Wall-clock time:** about 12 hours with 8 parallel jobs (RenkuLab request), or a night with 16 or more threads on a laptop.

## Deviations introduced by the logging trainer

All are relative to the authors' `sb3/train.py`, with the expected impact:

- **Budget:** 2M cap instead of 5M. Only matters for MDPs solved between 2M and 5M; none of the rerun MDPs has a paper value above about 1M.
- **Evaluation:** every 1,000 steps instead of every 10,000. This changes when R1 can fire (finer resolution); it doesn't change training.
- **No early stopping:** runs continue past the first success. This doesn't change any rule's first-hit step.
- **DQN ε schedule:** decay given in absolute steps (500k or 5M), so `exploration_fraction` = decay / cap. With a 2M cap, the 5M setting ends at ε ≈ 0.60, exactly as the paper's 5M runs would be at 2M.
- **PPO iteration** (for R2) = one rollout of 8 × n_steps steps. **DQN** has no natural iteration, so we use 1,000-step windows (our choice).
