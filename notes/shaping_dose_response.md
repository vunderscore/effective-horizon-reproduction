# Claim 3: reward-shaping dose-response (theory side)

*8 Nov 2026. Numbers: `results/scaled_shaping/output.txt` (`analysis/scaled_shaping_summary.py`).*

## Result first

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

DQN (and PPO if time allows) on DoorKey-6x6 at c ∈ {−1, 0, 0.5, 1, 2} and LavaCrossingS9N1 at c ∈ {0, 0.5, 1, 2}, 5 seeds each, scored with the same rules R1–R5 as the main reruns. Each run uses `--optimal-return` from the table above.
