"""Claim 3 'why': what does DQN do on shaped DoorKey-6x6? (from the training logs of the 90 DQN shaping runs)

For each shaping strength c and epsilon setting, per 100k-step window of training: the share of episodes that
reach the goal, the share that collect the key bonus but not the goal, and the first step at which any episode
reached the goal. Episode outcomes are read from the return:
goal reached <=> return above the largest return possible without the goal (bonuses are 0.2*c each).

Usage (from the repo root): python analysis/shaping_dqn_behaviour.py > results/shaping_why/dqn_behaviour.txt
"""
import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = "results/shaping"
WIN = 100_000


def classify(ret, c):
    no_goal_max = max(0.4 * c, 0.0)  # key + door bonus at most, without the goal
    goal = ret > no_goal_max + 0.3
    bonus_only = (~goal) & (ret > 1e-6) if c > 0 else np.zeros(len(ret), bool)
    return goal, bonus_only


def main():
    rows, firsts = [], []
    for d in sorted(glob.glob(os.path.join(ROOT, "MiniGrid-DoorKey-6x6-*", "DQN_*"))):
        meta = json.load(open(os.path.join(d, "meta.json")))
        c = meta["shaping_scale"]
        ep = pd.read_csv(os.path.join(d, "episodes.csv"))
        goal, bonus = classify(ep.ret.values, c)
        ep["goal"], ep["bonus_only"], ep["win"] = goal, bonus, (ep.step // WIN) * WIN
        setting = f"eps{meta['eps_decay_steps'] // 1000}k"
        g = ep.groupby("win")[["goal", "bonus_only"]].mean()
        for w, r in g.iterrows():
            rows.append(dict(c=c, setting=setting, seed=meta["seed"], window=w, goal=r.goal, bonus_only=r.bonus_only))
        idx = np.flatnonzero(goal)
        firsts.append(dict(c=c, setting=setting, seed=meta["seed"],
                           first_goal_step=ep.step.values[idx[0]] if len(idx) else np.inf,
                           goal_episodes=int(goal.sum()), episodes=len(ep),
                           goal_share_last_200k=float(ep[ep.step > ep.step.max() - 200_000].goal.mean())))
    df, fs = pd.DataFrame(rows), pd.DataFrame(firsts)
    pd.set_option("display.width", 200)
    print("Per run: when did DQN first reach the goal, and how often did it reach it overall / at the end?")
    print(fs.sort_values(["c", "setting", "seed"]).to_string(index=False))
    print("\nMedian over seeds, per 100k-step window: share of episodes reaching the goal (G) and collecting a bonus but not the goal (B)")
    for setting in sorted(df.setting.unique()):
        t = df[(df.setting == setting) & (df.window <= 1_900_000)]
        piv_g = t.groupby(["window", "c"]).goal.median().unstack()
        piv_b = t.groupby(["window", "c"]).bonus_only.median().unstack()
        out = pd.concat({"G": piv_g, "B": piv_b}, axis=1).iloc[::2]
        print(f"\n{setting}:")
        print(out.round(2).to_string())


if __name__ == "__main__":
    main()
