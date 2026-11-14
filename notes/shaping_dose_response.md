# Claim 3: reward-shaping dose-response

*Theory side 8 Nov 2026, DQN runs 10 Nov 2026, PPO runs 13 Nov 2026, shaping kinds 13–15 Nov 2026 (`results/shaping_kinds/`). Numbers: `results/scaled_shaping/output.txt` (`analysis/scaled_shaping_summary.py`) and `results/shaping_runs/output.txt` (`analysis/shaping_runs.py`). Runs: `results/shaping/` (90 DQN + 90 PPO runs; raw logs in `results/shaping_raw_logs.tar.gz`).*

## Other kinds of shaping: training runs (15 Nov)

**Result: H gets the direction of the effect right in only 7 of 20 cases (2 games × 2 algorithms × 5 bonuses). EPW and the random-play baseline do no better (5/20 each). H is useful where it is finite on DoorKey. Its "impossible" (H = ∞) is wrong for PPO in 5 of 6 cases, and on LavaCrossing in particular it is wrong for every kind.**

Setup: 160 runs (4 kinds × 2 games × PPO/DQN × 2 settings × 5 seeds, cap 2M), plus the "none" (c = 0) and "authors" (c = 1) runs from the dose-response set. Rule R3, median over seeds, min over settings. Script: `analysis/shaping_kinds_runs.py` → `results/shaping_kinds/runs.txt`. Raw logs: `results/shaping_kinds_raw_logs.tar.gz`.

| Bonus | DoorKey H | PPO steps | DQN steps | LavaCrossing H | PPO steps | DQN steps |
|---|---|---|---|---|---|---|
| none | 4.98 | 165k | 240k | 3.72 | 132k | not by 2M |
| authors' bonus | 4.64 | 287k | not by 2M | 4.57 | 79k | 871k |
| ideal potential (true steps to goal) | **3.79** | **97k** | 200k | ∞ | 101k | **381k** |
| straight-line potential | ∞ | **not by 2M** | 344k | ∞ | 84k | not by 2M |
| noisy potential | ∞ | 252k | **not by 2M** | ∞ | 116k | not by 2M |
| −0.01 per step | 7.06 | **605k** | **473k** | ∞ | 591k | 473k |

"Not by 2M" = the median seed is unsolved by 2M steps. Bold = H's prediction holds.

**Where H is right:**
- **The ideal potential-based bonus speeds PPO up on DoorKey** (165k → 97k, 1.7×), as H's drop from 4.98 to 3.79 predicts. For DQN it is 1.2× faster (240k → 200k), which is within our ±25% "about the same" band, so H's predicted speed-up counts as only partly confirmed there.
- **The step penalty slows both algorithms down on DoorKey** (PPO 3.7×, DQN 2×), as H's rise to 7.06 predicts. (Partly because "optimal" now means the exact shortest path, which is a stricter target.)
- **The straight-line potential stops PPO** on DoorKey (8 of 10 runs unsolved), and **the noisy potential stops DQN** (10 of 10 unsolved), as H = ∞ says.

**Where H is wrong:**
- **On LavaCrossing, H says all four new bonuses make the task impossible, but PPO solves every one of them** (84k–591k), three of them faster than or about as fast as without shaping. This is the random-rollout artefact explained below: under random play a lava death scores above a time-out, but PPO does not learn from random play.
- **DQN on LavaCrossing:** the ideal potential and the step penalty both make DQN *succeed* where it fails without shaping (381k and 473k against "not by 2M"). H says both are impossible.
- **On DoorKey, the same "∞" is right for one algorithm and wrong for the other:** the straight-line potential stops PPO but not DQN (344k), and the noisy one stops DQN but not PPO (252k). So H = ∞ does not mean "unsolvable in practice".
- **The authors' bonus** is predicted wrong for both algorithms on both games (as in the dose-response runs).

**How the other predictors do:**

| Directions right (of 5 bonuses) | H | EPW | 1/P(random optimal) |
|---|---|---|---|
| DoorKey PPO | 3 | 1 | 1 |
| DoorKey DQN | 2 | 0 | 2 |
| LavaCrossing PPO | 0 | 2 | 2 |
| LavaCrossing DQN | 2 | 2 | 0 |
| **Total (of 20)** | **7** | **5** | **5** |

- Without the ±25% band (any difference counts) the totals are H 8, EPW 7, 1/P 9. So none of the three is clearly better: the ranking flips with this choice.
- Rank correlation over the 6 versions per game (n = 6, descriptive only): H +0.64 (DoorKey PPO), +0.43 (DoorKey DQN), +0.07 (Lava PPO), −0.29 (Lava DQN). EPW: +0.39, +0.31, +0.52, +0.55.
- **EPW gets LavaCrossing right more often** because it says the ideal potential makes planning trivial (EPW = 1). That fits: both algorithms solve that version easily. EPW is computed with exact values, not random rollouts, so the lava artefact does not affect it.

**Side finding for the DQN "why":** the ideal potential does *not* make DQN get stuck on DoorKey (10/10 seeds solved, 200k), unlike the authors' bonus (0/10) and the noisy potential (0/10). So DQN's failure is not caused by bonuses in general.
- It happens with the authors' bonus, which pays at a few special moments (picking up the key, opening the door).
- It also happens with the noisy potential. Its noise (sd 0.1) is larger than the ideal potential's rise per step (0.4 / 14 ≈ 0.03), so it creates many small bumps along the way.
- Bonuses that rise smoothly work for DQN: the ideal potential, and even the misleading straight-line one (344k).
- Our hypothesis: DQN gets stuck on local bumps in the bonus, not on bonuses as such. This fits the "settles on a local optimum worth 0.2" finding in `notes/why_findings.md`. We have not tested it further.

## Other kinds of shaping: theory side (13 Nov)

**Result: on DoorKey, the ideal potential-based bonus is the only bonus for which H predicts a clear speed-up (H 4.98 → 3.79). On LavaCrossing, H becomes ∞ for every new kind, even though none of them changes the optimal behaviour.**

Why we built these: the authors test only their own bonuses. Potential-based shaping (Ng et al. 1999) is the textbook "safe" kind, because it cannot change the optimal policy. A step penalty is MiniGrid's usual way of rewarding speed. If H is a good predictor, it should say "easier" for a good potential and "no help" or "harder" for a bad one.

Built by `analysis/build_shaping_kinds.py` (output: `results/shaping_kinds/build.txt`). H, k_min and EPW were computed with the authors' Julia code (`analysis/shaping_kinds_theory.py` → `results/shaping_kinds/theory.txt`).

| Shaping | DoorKey-6x6: H (k_min, EPW) | LavaCrossingS9N1: H (k_min, EPW) |
|---|---|---|
| none | 4.98 (1, 14) | 3.72 (1, 14) |
| authors' bonus | 4.64 (1, 14) | 4.57 (1, 10) |
| potential = true steps to goal | **3.79 (1, 1)** | ∞ (7, 1) |
| potential = straight-line distance | ∞ (6, 13) | ∞ (7, 14) |
| true potential + noise (sd 0.1) | ∞ (3, 12) | ∞ (6, 13) |
| −0.01 per step | 7.06 (1, 14) | ∞ (13, 14) |

- **The ideal potential works as expected on DoorKey.** EPW drops to 1: one step of greedy look-ahead is enough. H drops by 1.2, which predicts about 8× fewer steps.
- **On LavaCrossing it does not, and the reason is how H is computed, not the task.**
  - H uses random rollouts. On LavaCrossing most random episodes end in lava or by running out of time.
  - With Φ = 0 at the end, the bonuses over a whole episode add up to −Φ(start) for *any* episode that ends, whether at the goal or in lava. An episode that runs out of time gets only Φ(last state) − Φ(start), which is less.
  - So under random play, falling into lava looks better than wandering until the time limit. On DoorKey there is no lava (the only ending is the goal), which is why the same bonus works there.
  - The step penalty does something similar: an early death saves penalties.
  - **Checked by simulation** (20,000 random episodes per MDP; `analysis/shaping_kinds_why.py` → `results/shaping_kinds/why.txt`). On LavaCrossing, 75% of random episodes end in lava and 25% run out of time. Mean shaped return:

    | LavaCrossing, random play | ends in lava | runs out of time |
    |---|---|---|
    | no shaping | 0 | 0 |
    | true-distance potential | **+0.37** | +0.08 |
    | straight-line potential | **+0.40** | +0.10 |
    | noisy potential | **+0.36** | +0.06 |
    | −0.01 per step | **−0.40** | −1.00 |

    In every case, dying in lava scores better than surviving. Without shaping the two score the same (0).
  - The straight-line and noisy potentials fail on DoorKey too, for a simpler reason: they point the wrong way (through walls, past the key and door) in many states.
  - Random-rollout Q-values then point the wrong way, so k_min jumps to 6–13 and H becomes ∞. The optimal policy is unchanged.
  - Note the mismatch for the ideal potential on LavaCrossing: EPW is 1 (exact planning is trivial) but H is ∞ (random-rollout planning fails).
- **A step penalty also changes what "optimal" means.** Only the shortest path is now optimal, so the success test becomes much stricter (P(random episode optimal) 2.5e-11 on DoorKey). This is part of why its H goes up.
- **Training runs:** done 15 Nov; see the section above. (118 of the 160 were redone after a state-lookup bug was fixed on 14 Nov; `notes/progress_log.md`.)

## PPO results (13 Nov): H also misses PPO's response

Same 90-run design as DQN (2 rollout lengths × 5 seeds per c, cap 2M, rule R3):

| Game | | c = −1 | c = 0 | c = 0.5 | c = 1 | c = 2 |
|---|---|---|---|---|---|---|
| DoorKey-6x6 | H | ∞ | 4.98 | 5.19 | 4.64 | 4.24 |
| DoorKey-6x6 | PPO steps | not by 2M | **165k** | 285k | 287k | 370k |
| DoorKey-6x6 | DQN steps | not by 2M | **240k** | not by 2M | not by 2M | not by 2M |
| LavaCrossingS9N1 | H | – | 3.72 | 4.07 | 4.57 | ∞ |
| LavaCrossingS9N1 | PPO steps | – | 132k | **75k** | 79k | 89k |
| LavaCrossingS9N1 | DQN steps | – | not by 2M | 1.22M | **871k** | 1.45M |

- **DoorKey:**
  - H says c = 1 and c = 2 should be easier than no shaping.
  - PPO gets *slower* with every bonus strength: 1.7× at c = 0.5 and c = 1, 2.2× at c = 2. It still solves them, unlike DQN.
  - Late in training, 40–60% of PPO's episodes end with only the key bonus, so PPO is partly pulled towards the bonus too.
  - Reversed shaping (c = −1) is unsolved by both algorithms, as H = ∞ predicts.
- **LavaCrossing:**
  - H says shaping makes it steadily harder, and c = 2 impossible.
  - PPO gets *faster* with shaping (1.5–1.8×), and c = 2 is solved in 89k steps.
  - This is the same direction as DQN and as EPW (14 → 10).
- **So, on these two games, H's prediction of how shaping strength changes difficulty is wrong for both algorithms.** It gets one thing right: reversed bonuses on DoorKey make it unsolvable.
- **The dataset's PPO story does not reproduce.** The dataset says the authors' shaping makes PPO about 6× faster on DoorKey-6x6 (1.1M → 180k). In our runs it makes PPO 1.7× slower (165k → 287k).
  - Our unshaped number is also well below the dataset's and the paper's (722k in Table G.4). Our runs use the released code and settings; this is another example of the dataset/paper PPO numbers not matching reruns.

## DQN results first (10 Nov)

**The effective horizon does not predict how DQN reacts to shaping strength in either game.** The two "∞" predictions also do not come out as the theory says.

| Game | c = −1 | c = 0 | c = 0.5 | c = 1 | c = 2 |
|---|---|---|---|---|---|
| DoorKey-6x6, H | ∞ | 4.98 | 5.19 | 4.64 | 4.24 |
| DoorKey-6x6, DQN steps (R3) | not by 2M | **240k** | not by 2M | not by 2M | not by 2M |
| LavaCrossingS9N1, H | – | 3.72 | 4.07 | 4.57 | ∞ |
| LavaCrossingS9N1, DQN steps (R3) | – | not by 2M | 1.22M | **871k** | 1.45M |

"Not by 2M" = at least 3 of 5 seeds were not solved within 2M steps in both settings. (The paper's cap is 5M, so these may be solvable later.)

- **DoorKey:**
  - Theory says any positive shaping (c = 0.5, 1, 2) should be about as easy as none, or easier.
  - DQN solves the unshaped game in 240k steps, but **fails at every positive strength** (28 of 30 runs unsolved by 2M).
  - Late in training, DQN's most common return is exactly one bonus (0.2 × c; 69–88% of late episodes). It keeps collecting a bonus but never reaches the goal.
  - At c = 1 this matches the dataset (DQN unsolved; PPO is 6× faster than without shaping), so the failure is not caused by our scaling code.
  - c = −1 also fails, as predicted. But it cannot be told apart from the other strengths.
- **LavaCrossing:**
  - Theory says shaping makes it steadily harder (H 3.72 → 4.07 → 4.57 → ∞).
  - DQN shows the opposite for c = 0 to 1. Without shaping it is not solved by 2M (dataset: 2.7M). With shaping it is solved in 0.9–1.2M.
  - c = 2, predicted "∞", is solved (1.45M), close to c = 0.5.
  - EPW drops from 14 to 10 with any shaping. That predicts "shaping helps", which is the direction DQN shows.
- This agrees with the dataset-only check of Table 3a: for DQN, EH Spearman was 0.20, and EPW was better at 0.48.
- **A side effect of the success rule:** on LavaCrossing c = 0.5, the *greedy* policy is optimal after 59k steps (R1), but the *training* episodes only become mostly optimal after 1.2M (R2/R3). The exploring policy keeps walking into lava. Training-episode rules therefore measure "safe exploration", not "has learned the task".

**Limits:**
- One game per kind of shaping, DQN only, 2M cap, 5 seeds × 2 settings.
- These results say H misses DQN's response here. They do not say whether H predicts PPO's response (PPO runs: next).

## Theory side (8 Nov)

The authors' own Julia code predicts **very different difficulty at different shaping strengths**, sometimes in opposite directions for the two games:

| Game (shaping) | c = −1 | c = 0 (none) | c = 0.5 | c = 1 (paper) | c = 2 |
|---|---|---|---|---|---|
| DoorKey-6x6 (door + key bonus): H | **∞** (k_min 16) | 4.98 | 5.19 | 4.64 | 4.24 |
| LavaCrossingS9N1 (distance to goal): H | 3.55 (task changes, see below) | 3.72 | 4.07 | 4.57 | **∞** (k_min 10) |

H = effective horizon (k = 1 bound). Lower = easier. One unit of H means 6× more predicted samples. "∞" means the k = 1 bound fails: acting greedily on the random policy's values is no longer optimal.

So there are two strong, testable predictions:
1. **Reversed door/key shaping (c = −1) makes DoorKey-6x6 far harder.** The goal is still the same (optimal return 0.8 = 1 − 0.2 penalty).
2. **Doubling distance shaping (c = 2) makes LavaCrossing far harder**, even though c = 1 already makes it slightly harder than no shaping.

The middle strengths (DoorKey 0.5 / 1 / 2) differ by less than 1 unit of H, so theory predicts only small differences (at most about 6×). Seed noise may hide them.

## Checks

- Rebuilding c = 0 reproduces the dataset's base DoorKey-6x6 analysis exactly (k_min 1, EPW 14, H 4.9807). So the rebuild is exact.
- c = 0 and c = 1 are the dataset's own MDPs; we use the dataset's values for them.
- The training wrapper (`train_logged.py --shaping-scale c`) leaves the authors' shaping code unchanged. It only rescales the shaping part of the reward. It was checked against the base and shaped environments on random episodes.

## Caveats

- **LavaCrossing c = −1 changes the task.** The authors' shaping has no "potential reset" at episode end. With reversed distance shaping, the best return (0.1) comes from a different behaviour than reaching the goal. Its H is not comparable with the others, so we will drop it or report it separately.
- **DoorKey c = 0.5 is predicted harder than no shaping (5.19 vs 4.98).** That seems odd for a helpful bonus. Possible reason: the k = 1 bound depends on the smallest Q-value gap, and a small bonus can shrink a gap. We have not checked this yet.
- **DoorKey-8x8 postponed.** The bound takes over an hour per strength on 9,244 states. For it we only have the dataset's c = 0 / c = 1 values.

## Next

- The same 90-run set for PPO (`python scripts/run_rerun_set.py --shaping --algos PPO`). In the dataset at c = 1, PPO's response follows H's direction in both games, so PPO is the fair test of the claim.
