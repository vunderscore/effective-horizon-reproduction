# Step 1: Code check (Effective Horizon reproduction)

*Status as of 31 Oct 2026. Environment: cloud workspace with 2 CPU cores, about 7 GB RAM and no GPU.*

## Summary

| Check | Result |
|---|---|
| Repo test suite (Python) | **Passes after 3 environment fixes.** 1 test (behaviour-cloning pretraining) fails because of a newer PyTorch. That test isn't needed for our claims. |
| MDP analysis (Julia): `analyze_mdp.jl` + `compute_gorp_bounds.jl` on 3 bundled MDPs | **Exact match** with the authors' saved outputs: every JSON field and every value-distribution array. |
| GORP (Julia, k=1) on Freeway-10 | Median 8,700 steps. That is below its own effective-horizon bound of 11,100, as the theory predicts. |
| PPO/DQN on MiniGrid Empty-5x5 (paper protocol: 5 seeds × 2 hyperparameter settings) | **Does not match.** We measure PPO 5,272 and DQN 5,349; the paper (Table G.4) reports PPO 1,020 and DQN 232. The cause is the way the code detects success (see Finding 1). |
| PPO/DQN on MiniGrid KeyCorridorS3R1 (reduced: 3 seeds, 1 setting) | **Same order of magnitude.** We measure PPO 2.36×10⁵ and DQN 1.28×10⁵; the paper reports 3.31×10⁵ and 1.72×10⁵ (about 0.7× theirs). See Finding 3. |

## 1. Analysis check: detail

We recomputed the following from the bundled `consolidated.npz` files, writing into a separate folder and comparing with the authors' files:

| MDP | Horizon | Fields matching (analysis / bounds) | min k | EPW W | H bound (App. C) | H bound sample complexity |
|---|---|---|---|---|---|---|
| freeway_10_fs30 | 10 | 12/12, 6/6 | 1 | 6 | 4.29 | 11,100 |
| maze_easy_l0_30_fs1 | 30 | 12/12, 4/4 | 1 | 1 | 1.32 | 16,200 |
| MiniGrid-KeyCorridorS3R1-v0 | 100 | 12/12, 4/4 | 1 | 15 | 4.07 | 14,640,000 |

These also agree with the paper's Table G.3. For example, Freeway10: H 4.3, W 6. KeyCorridorS3R1: H 4.1, W 15.

Runtime: under 30 s for `analyze_mdp.jl`. `compute_gorp_bounds.jl` took 30 s to 18 min at k=1, and gets much slower at k=2.

Caveat: this shows the *code is deterministic and the released files are consistent with it*. It does not independently check that the formulas are correct. That would need our own implementation; see Directions 3 and 4.

## 2. GORP check

Command: `run_gorp.jl --k 1 --num_runs 101 --optimal_return 1` on Freeway-10. We computed the optimal return (1) ourselves by backward induction.

Result: median sample complexity **8,700**. Final median return is 1, which is optimal. In 46 of the 101 runs GORP didn't find the optimum. That is by design: the script searches for the smallest m with which GORP succeeds at least half the time.

We still need to compare this with the dataset's `sample_complexity_gorp_k_1` once we have `summary.csv`.

## 3. PPO/DQN check: detail and Finding 1

Protocol used (Appendix F): SB3 defaults from the repo; γ = 0.99 for MiniGrid; PPO `n_steps` ∈ {128, 1280}; DQN `exploration_fraction` ∈ {0.1, 1} with `learning_starts=0`; seeds 0–4. Sample complexity is the median over seeds, then the minimum over settings.

| | n_steps / ε-fraction | Per-seed sample complexity | Median |
|---|---|---|---|
| PPO | 128 | 5640, 5200, 5008, 5360, 5272 | **5,272** |
| PPO | 1280 | 6440, 5960, 5968, 5504, 5712 | 5,960 |
| DQN | 0.1 | 5088, 5220, 5349, 5455, 5789 | **5,349** |
| DQN | 1 | 5432, 5666, 6061, 5972, 5455 | 5,666 |

**Finding 1: how success is detected sets a floor of about 100 episodes.** In the released code (`sb3/train.py`, `LogMedianRewardCallback`), training only stops early once the median return over the last 100 *training* episodes is optimal. The check only runs once 100 episodes have been collected. A second check, a deterministic evaluation, runs only every 10,000 steps.

On Empty-5x5, episodes last about 50 steps, and the agents already reach the goal most of the time (mean return about 0.79 after 3k steps). So every run stops right after episode 100, at about 5,000 steps. DQN stopped at exactly episode 100.

So the measured number is **"steps needed to collect 100 episodes," not "steps needed to learn."** The paper's 1,020 and 232 can't be produced by this rule. Appendix F describes a different rule: "more than half of the training episodes *during an iteration*."

*Why this matters:* every MDP easy enough to be solved within about 100 episodes is squashed onto the same floor. That can affect the Spearman correlations in Table 2. This is a candidate stress-test claim: *do the Table 2 conclusions survive a different success-detection rule?*

### KeyCorridorS3R1 (reduced protocol: 3 seeds, PPO n_steps=128, DQN ε-fraction 0.1, 1M-step cap)

| | Per-seed sample complexity | Median | Paper (Table G.4) |
|---|---|---|---|
| PPO | 340,640, 213,248, 236,024 | **236,024** | 331,000 (dataset: 1,100,055) |
| DQN | 189,759, 121,908, 128,202 | **128,202** | 172,000 (dataset: 1,788,800) |

Each run took 3–7 minutes here with one thread.

**Finding 3: on a medium-difficulty MDP, deep RL does reproduce, and every success came from the training-episode rule.** Our medians are within a factor of about 1.4 of the paper's, which is reasonable given 3 seeds and one hyperparameter setting. But all 6 runs stopped through the "median of last 100 training episodes is optimal" rule. In every run, the most recent deterministic evaluation (argmax/greedy policy) still had return 0. So "found an optimal policy" here means the *stochastic training behaviour* is mostly optimal, not that the greedy policy is. The paper mentions this rule in Appendix F, but in our runs it decided every success. This is worth stating precisely in the report.

**Finding 2: the public code was released after the paper.** In the public git history, the SB3 trainer was added on 2023-12-09 ("Switch to stable baselines 3"). *Correction (2 Nov):* our PDF is **arXiv v3 (11 Jan 2024), the NeurIPS 2023 camera-ready version**, not the double-blind submission. The "Redacted for double-blind review" lines are leftovers in its datasheet appendix. So the SB3 code existed publicly when this version was posted. The dataset (`summary.csv`) does **not** match the paper's Table G.4 for PPO/DQN either; see `notes/dataset_comparison.md`.

## Deviations log (setup)

| # | Deviation from the authors' setup | Why | Expected impact |
|---|---|---|---|
| D1 | Python 3.10.20 with unpinned dependency versions resolved in Oct 2026 (e.g. SB3 2.2.1, gymnasium 0.29.1, minigrid 2.2.1) | Repo pins ranges, not exact versions | Small; watch for library-version effects |
| D2 | Atari ROMs copied from the `ale-py` 0.10.1 wheel into AutoROM's folder (ale-py stays 0.8.1) | AutoROM download blocked in our workspace | None expected (same ROM files) |
| D3 | Added `setuptools<70` | `sacred` needs `pkg_resources`; missing from repo requirements | None (packaging bug in repo) |
| D4 | Julia 1.9.4 from conda-forge; packages from GitHub instead of the Julia package server | Official Julia servers blocked | None observed: outputs match exactly |
| D5 | `OMP_NUM_THREADS=1` per training run | 2-core machine; thread oversubscription made runs 10× slower | Speed only |
| D6 | PPO/DQN training budget capped at 500k (Empty-5x5) / 1M (KeyCorridor) instead of 5M | Compute | Only matters for runs that don't converge before the cap |
| D7 | KeyCorridor: 3 seeds, one setting per algorithm (paper: 5 seeds × 2) | Kept the first check small (runs turned out to take 3–7 min each) | Weaker estimate; reported as such |
| D8 | Behaviour-cloning test fails (PyTorch ≥2.6 `weights_only` default) | Library change | Affects only claim C4 (exploration policies), which we dropped |
| D9 | 240 reruns (`scripts/train_logged.py`): no early stopping, greedy eval every 1k steps (authors: 10k), all four success rules logged, run until all rules fire + 200k steps or 2M steps | Needed to score R1–R4 from one run; compute | None on R3 (same rule as released code). The 2M cap does not change any aggregated value (checked in `analysis/table2_reruns.py`) |
| D10 | Reruns on a Windows laptop (Anaconda, same pinned training packages, `setup/requirements-train.txt`) | Compute | A 1-minute test gave identical results to the cloud workspace |
| D11 | Shaping strengths c ≠ 1 (`--shaping-scale`): reward = base + c × (authors' shaping) | Claim 3 dose-response (our extension) | Not a reproduction of a paper number; c = 0 / 1 equal the authors' MDPs exactly |

## Paper inconsistencies noticed

- Table 7 (DQN) lists two learning rates: 10⁻⁴ and 10⁻³. The code uses 10⁻⁴.
- Appendix F's success rule ("more than half of the training episodes during an iteration") differs from the released code's rule (median of the last 100 training episodes, checked only after 100 episodes).

## Reproduce

Scripts are in `scripts/` and outputs in `results/`; see the README for the exact commands.
