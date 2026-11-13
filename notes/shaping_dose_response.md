# Claim 3: reward-shaping dose-response

*Theory side 8 Nov 2026, DQN runs 10 Nov 2026, PPO runs 13 Nov 2026. Numbers: `results/scaled_shaping/output.txt` (`analysis/scaled_shaping_summary.py`) and `results/shaping_runs/output.txt` (`analysis/shaping_runs.py`). Runs: `results/shaping/` (90 DQN + 90 PPO runs; raw logs in `results/shaping_raw_logs.tar.gz`).*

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
