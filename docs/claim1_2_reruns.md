# Claims 1 and 2a: our 240 reruns and Table 2 under four success rules

*9 Nov 2026. Numbers: `results/table2_reruns/output.txt` (`python analysis/table2_reruns.py`). Runs: `results/reruns/` (scores, metadata; raw logs in `results/reruns_raw_logs.tar.gz`).*

Setup: 12 MiniGrid MDPs × PPO/DQN × 2 hyperparameter settings × 5 seeds = 240 runs, with the authors' code and hyperparameters. Every run is scored with four "when is it solved?" rules:
- **R1:** the greedy policy is optimal at an evaluation for the first time.
- **R2:** more than half of a training iteration's episodes are optimal. This is the rule Appendix F describes.
- **R3:** the median of the last 100 training episodes is optimal. This is the rule in the released code.
- **R4:** the greedy policy is optimal at 3 evaluations in a row.

Sample complexity = median over seeds, min over settings, as in the paper.

## Results first

1. **Our runs reproduce the paper's numbers, not the dataset's.**
   - With the released code's rule (R3), our median ratio to the paper's Table G.4 is **1.00× (PPO) and 1.03× (DQN)**.
   - The dataset's DQN numbers are about **8× higher** than ours (ours/dataset = 0.12×). In 4 of the 12 MDPs the dataset says DQN never solved them; we solved all 4.
   - Rank agreement with the paper is high (Spearman 0.95 PPO, 0.98 DQN). With the dataset it is lower (0.87, 0.88).
   - So the dataset's DQN column is the odd one out among the three sources.
2. **The success rule changes the numbers a lot on easy MDPs, and little on hard ones.**
   - PPO on Empty-5x5: 1k steps (R2) against 84k (R1).
   - DoorKey-8x8 and FourRooms: all rules within about 1.5× of each other.
   - Rules based on the greedy policy (R1, R4) give numbers about 2× the paper's for PPO and 1.2–1.4× for DQN (median ratio). Rules based on training episodes (R2, R3) give about 0.7–1.0×.
3. **"Effective horizon beats the other bounds" holds under every rule, but 12 MDPs are too few to be sure.**
   - Of the five bounds in the paper's Table 2, the effective-horizon bound has the highest Spearman correlation under every rule, for both algorithms: PPO 0.79–0.87, DQN 0.86–0.94.
   - Its lead over EPW is +0.10 to +0.15 under every rule, for PPO and DQN. That is the same direction and size as on the paper's numbers (+0.07, +0.10).
   - Game-clustered 95% CIs include 0 (for example, DQN R3: +0.14, CI [−0.03, +0.69]).
   - The ranking of the bounds barely changes from rule to rule.
4. **The dataset's "H does not beat EPW for DQN" result does not reappear in our runs.** On the dataset's DQN numbers the difference is −0.02. On ours it is +0.10 to +0.15 under all four rules. Together with point 1, this suggests that earlier finding comes from the dataset's DQN numbers, not from DQN itself.
5. **The simple baseline 1/P(random episode optimal) is as good as the effective horizon** on these 12 MDPs. Under every rule the two are within ±0.07 Spearman.

## Update 12 Nov: the paper's own rule and the full released-code rule

We added three rules computed from the same logs (no new runs):
- **R6:** R1 or R2, whichever comes first. This is exactly what Appendix F describes.
- **R7:** greedy evaluation, but only every 10,000 steps (the released code's evaluation frequency).
- **R8:** R3 or R7, whichever comes first. This is the full released-code rule.

| Rule | Ours / paper, PPO | Ours / paper, DQN |
|---|---|---|
| R6 (paper's text) | 0.72× | 0.86× |
| R8 (released code) | 1.00× | 1.03× |

- **R6 equals R2 in every PPO run and in 76 of the 120 DQN runs.**
  - In the other 44 DQN runs, mostly with the slow ε decay, the greedy evaluation fires first.
  - After taking the median of 5 seeds and the better setting, R6 and R2 differ only on DQN DoorKey-8x8 and Empty-16x16, by less than 0.5%.
- **R8 gives the same aggregated numbers as R3 for all 24 task–algorithm pairs.** In 44 DQN runs (41 with the slow ε decay) the 10k evaluation fires first, but the aggregated numbers are unchanged.
- *(Corrected 13 Dec: this section first said "in every run" and "never fires first". Counts: `results/reruns/runs_scored.csv`.)*
- So the **paper's tables match the released code's rule, not the rule its text describes**. The text's rule would give somewhat smaller numbers (0.7–0.9×).
- The conclusions do not change: EH − EPW is +0.15 (R6) and +0.15 / +0.14 (R8, PPO / DQN). The CIs still include 0.
- Greedy evaluation every 10k steps (R7, close to the follow-up paper's rule) gives DQN numbers of only 0.18× the dataset. So that rule does **not** explain the dataset's DQN values either.

## Main table (Spearman ρ, log sample complexity vs log bound; 12 MDPs)

| Bound | PPO paper | PPO R1 | PPO R2 | PPO R3 | PPO R4 | DQN paper | DQN dataset | DQN R1 | DQN R2 | DQN R3 | DQN R4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Effective horizon | **0.93** | **0.82** | **0.87** | **0.87** | **0.79** | 0.92 | 0.84 | 0.90 | **0.92** | **0.94** | 0.86 |
| EPW | 0.87 | 0.67 | 0.71 | 0.73 | 0.66 | 0.83 | 0.86 | 0.80 | 0.78 | 0.79 | 0.75 |
| Covering length | 0.81 | 0.73 | 0.78 | 0.78 | 0.75 | 0.72 | 0.52 | 0.67 | 0.74 | 0.75 | 0.64 |
| UCB | 0.78 | 0.63 | 0.68 | 0.66 | 0.59 | 0.84 | 0.64 | 0.83 | 0.84 | 0.87 | 0.75 |
| 1/P(random optimal) | 0.91 | 0.75 | 0.79 | 0.81 | 0.73 | **0.93** | **0.88** | **0.92** | 0.90 | 0.92 | **0.87** |

AUROC and accuracy are not shown: every MDP was solved under every rule, so there is nothing to classify.

## Other things we noticed

- **2M-step cap.** We cap runs at 2M steps; the paper uses 5M. 30–39 single runs (out of 240) were not solved by 2M. None of them changes an aggregated number: every reported value comes from a setting where at most 2 of the 5 seeds were unsolved, so the median would be the same at 5M. The script checks this.
- **Training success without greedy success.** In 7 runs the training episodes became optimal but the greedy policy never was. Examples: PPO on SimpleCrossingS9N1 (3 seeds) and Empty-16x16. Greedy evaluation (R1/R4) is therefore not always "stricter but similar". Sometimes it fails outright.
- **Seed spread.** Within a setting, seeds differ by a median factor of about 1.5× (DQN) and about 3× (PPO). Some PPO cells reach 13–16× (Empty-16x16). Differences of under about 2× between rules or sources are within seed noise.
- **Dataset floor of 1,005 PPO steps** on Empty-5x5, Empty-8x8 and MultiRoom-N2-S4. Our R2/R3 give 1k–37k there. We think the dataset value is "solved in the first iteration" under some rule we have not identified (not confirmed).

## Limits

- 12 MiniGrid MDPs (9 different games) only. No Atari or Procgen. Bootstrap CIs are wide.
- We rerun the released code, so shared bugs or choices in that code are not tested.
- Each run uses one fixed setting per algorithm (2 settings, as in the paper). We did no tuning.
