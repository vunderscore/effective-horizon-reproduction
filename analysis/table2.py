"""Recompute the paper's Table 2 metrics (Spearman, median ratio, AUROC, accuracy)."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def bounds(m, eh_col):
    T, A, S = m.horizon.astype(float), m.num_actions.astype(float), m.num_states_consolidated.astype(float)
    L = np.ceil(np.log(2 * S * A) / m.min_state_action_occupancy)
    with np.errstate(over="ignore"):
        worst = T * np.ceil(A**T / 2)
    return {
        "Worst-case": worst,
        "Covering length": T * L,
        "EPW": T**2 * A**m.epw.astype(float),
        "UCB": S * A * T,
        "Effective horizon": m[eh_col],
    }


def metrics(bound, emp):
    bound, emp = np.asarray(bound, float), np.asarray(emp, float)
    conv = np.isfinite(emp)
    rho = spearmanr(np.log10(bound[conv]), np.log10(emp[conv])).correlation
    ratio = np.median(np.exp(np.abs(np.log(bound[conv]) - np.log(emp[conv]))))
    score = -np.log10(np.minimum(bound, 1e300))
    auroc = roc_auc_score(conv, score)
    acc = max(np.mean((score >= t) == conv) for t in np.append(np.unique(score), np.inf))
    return rho, ratio, auroc, acc


def table2(m, emp_cols, eh_col, extra=None):
    rows = []
    b = bounds(m, eh_col)
    if extra:
        b.update(extra)
    for name, bound in b.items():
        r = [name]
        for alg, col in emp_cols.items():
            other = emp_cols["DQN" if alg == "PPO" else "PPO"]
            bb = m[other] if name == "Other deep RL" else bound
            r += list(metrics(bb, m[col]))
        rows.append(r)
    cols = ["Bound"] + [f"{a} {k}" for a in emp_cols for k in ["rho", "ratio", "AUROC", "acc"]]
    return pd.DataFrame(rows, columns=cols)
