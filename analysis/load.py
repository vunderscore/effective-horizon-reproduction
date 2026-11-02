"""Load BRIDGE summary.csv (dataset v1.1) and the paper's Table G.4 (arXiv v3), matched by MDP."""
import re
import numpy as np
import pandas as pd

def paper_name(row):
    n, o = row.mdp_name, row.origin
    if o == "minigrid":
        return n.replace("MiniGrid-", "").replace("-v0", "").upper()
    if o == "atari":
        m = re.match(r"(.+)_(\d+)_fs\d+$", n)
        return m.group(1).replace("_", "").upper() + m.group(2)
    m = re.match(r"([a-z]+)_(easy|hard|exploration)_(?:l(\d+)_)?(\d+)_fs\d+$", n)
    game, diff, lvl = m.group(1).upper(), m.group(2), m.group(3)
    return game + {"easy": "E" + str(lvl), "hard": "H" + str(lvl), "exploration": "EX"}[diff]

def load(path_csv="data/summary.csv", path_g4="data/paper_table_G4.csv"):
    d = pd.read_csv(path_csv, index_col=0)
    d = d[d.type == "base"].copy()
    d["paper_name"] = d.apply(paper_name, axis=1)
    d["eh_bound_csv"] = d.horizon**2 * d.num_actions.astype(float)**d.effective_horizon
    g = pd.read_csv(path_g4).rename(columns={"mdp": "paper_name"})
    m = d.merge(g, on="paper_name", how="outer", indicator=True)
    return m
