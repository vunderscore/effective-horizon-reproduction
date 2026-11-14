"""Score logged training runs (scripts/train_logged.py) under every success rule.

Rules (notes/claims_and_controls.md):
  R1 eval-first-hit   first greedy evaluation with the optimal return
  R2 train-half       first iteration in which > 50% of finished training episodes are optimal
                      (PPO: one rollout; DQN: one --eval-every window, default 1,000 steps)
  R3 code rule        median of the last 100 training episodes optimal (released code)
  R4 sustained        greedy evaluation optimal at 3 consecutive evaluations
  R6 paper text       R1 or R2, whichever comes first (the rule Appendix F describes)
  R7 eval every 10k   R1, but only looking at evaluations on the 10,000-step grid (the released
                      code's evaluation frequency; greedy, so one episode is enough)
  R8 released code    R3 or R7, whichever comes first (median rule plus the 10k evaluation)
  R5 flag             MDP where a random episode is optimal with probability >= 0.5
                      (reward_optimal_probability in data/summary.csv); R1-R4 are then
                      reported with this flag so successes before learning can be excluded.

Per run, a rule's sample complexity is the training step at which it first holds, or
inf if it never holds before the run ended. Aggregation follows the paper (App. F):
median over seeds per hyperparameter setting, then the minimum over settings.

Usage (from the repo root):
    python scripts/score_runs.py results/reruns > results/reruns/scores.txt
writes results/reruns/runs_scored.csv and results/reruns/aggregated.csv.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

TOL = 1e-6
ONLINE_RULES = ["R1", "R2", "R3", "R4"]  # tracked live by the trainer
RULES = ONLINE_RULES + ["R6", "R7", "R8"]
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def first(steps, mask):
    idx = np.flatnonzero(mask)
    return float(steps[idx[0]]) if len(idx) else np.inf


def score_run(run_dir):
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    opt = meta["optimal_return"] - TOL
    ep = pd.read_csv(os.path.join(run_dir, "episodes.csv"))
    ev = pd.read_csv(os.path.join(run_dir, "evals.csv"))
    it = pd.read_csv(os.path.join(run_dir, "iterations.csv"))

    ev_ok = (ev.ret >= opt).values
    three = ev_ok & np.r_[False, ev_ok[:-1]] & np.r_[False, False, ev_ok[:-2]]
    med100 = ep.ret.rolling(100).median().values  # NaN until 100 episodes
    res = {
        "R1": first(ev.step.values, ev_ok),
        "R2": first(it.step.values, (it.n_episodes > 0) & (it.n_optimal > it.n_episodes / 2)),
        "R3": first(ep.step.values, med100 >= opt),
        "R4": first(ev.step.values, three),
        "R7": first(ev.step.values, ev_ok & (ev.step.values % 10_000 == 0)),
    }
    res["R6"] = min(res["R1"], res["R2"])
    res["R8"] = min(res["R3"], res["R7"])
    online = meta.get("online_rules_first_step", {})
    for r in ONLINE_RULES:  # consistency check against the trainer's live tracking
        live = online.get(r)
        live = np.inf if live is None else float(live)
        if live != res[r]:
            print(f"WARNING {run_dir}: {r} offline {res[r]} vs online {live}", file=sys.stderr)
    setting = f"nsteps{meta['n_steps']}" if meta["algo"] == "PPO" else f"epsdecay{meta['eps_decay_steps']}"
    env = meta["env"] if meta.get("shaping_scale") is None else f"{meta['env']}_c{meta['shaping_scale']:g}"
    if meta.get("shaping_kind"):
        env = f"{meta['env']}_{meta['shaping_kind']}"
    return dict(env=env, algo=meta["algo"], setting=setting, seed=meta["seed"],
                steps_run=meta["steps"], cap=meta["cap"], wall_seconds=meta["wall_seconds"],
                steps_per_second=meta["steps_per_second"],
                final_eval_ret=float(ev.ret.iloc[-1]) if len(ev) else np.nan, **res)


def main(root):
    metas = sorted(glob.glob(os.path.join(root, "**", "meta.json"), recursive=True))
    crashed = [p for p in metas if "error" in json.load(open(p))]
    for p in crashed:
        print(f"SKIPPED (run crashed, see its log): {os.path.dirname(p)}", file=sys.stderr)
    runs = [score_run(os.path.dirname(p)) for p in metas if p not in crashed]
    if not runs:
        print(f"No finished runs (meta.json) under {root}")
        return
    df = pd.DataFrame(runs)
    summ = pd.read_csv(os.path.join(REPO_ROOT, "data", "summary.csv"), index_col=0)
    p_rand = summ.set_index("mdp_name").reward_optimal_probability
    df["R5_random_solves"] = df.env.map(p_rand) >= 0.5
    df.to_csv(os.path.join(root, "runs_scored.csv"), index=False)

    pd.set_option("display.width", 220)
    print("Per run (steps at which each rule first holds; inf = never within the run):")
    print(df.drop(columns=["cap"]).to_string(index=False))

    agg = (df.groupby(["env", "algo", "setting"])[RULES]
             .agg(lambda s: float(np.median(s))).reset_index())
    agg["n_seeds"] = df.groupby(["env", "algo", "setting"]).seed.nunique().values
    best = agg.groupby(["env", "algo"])[RULES].min().reset_index()
    best["R5_random_solves"] = best.env.map(p_rand) >= 0.5
    ref = summ.set_index("mdp_name")
    best["dataset"] = [ref[f"sample_complexity_{a.lower()}"].get(e, np.nan) for e, a in zip(best.env, best.algo)]
    best.to_csv(os.path.join(root, "aggregated.csv"), index=False)
    print("\nPer setting (median over seeds):")
    print(agg.to_string(index=False))
    print("\nPer MDP and algorithm (min over settings), with the dataset value for reference:")
    print(best.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO_ROOT, "results", "reruns"))
