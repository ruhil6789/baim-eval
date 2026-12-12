"""Metrics and bootstrap statistics (numpy/scipy only)."""
from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import rankdata, spearmanr


def auroc(y_true, y_score) -> float:
    """AUROC via the rank-sum identity; ties get average ranks."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(y_score, dtype=float)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC needs both classes")
    ranks = rankdata(s)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def spearman(y_true, y_score) -> float:
    return float(spearmanr(y_true, y_score).statistic)


def bootstrap_ci(metric, y_true, y_score, n_boot=1000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for one metric over test items."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true)
    s = np.asarray(y_score)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        try:
            vals.append(metric(y[idx], s[idx]))
        except ValueError:  # resample with one class only
            continue
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(metric(y, s)), float(lo), float(hi)


def paired_bootstrap_diff(metric, y_true, score_a, score_b, n_boot=1000, alpha=0.05, seed=0):
    """CI for metric(A) - metric(B) on the same resampled items (paired).

    Report this absolute difference alongside relative improvement: relative
    percentages are unstable when the baseline is near its null value.
    """
    rng = np.random.default_rng(seed)
    y, a, b = map(np.asarray, (y_true, score_a, score_b))
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        try:
            diffs.append(metric(y[idx], a[idx]) - metric(y[idx], b[idx]))
        except ValueError:
            continue
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(metric(y, a) - metric(y, b)), float(lo), float(hi)


# --- Cluster-aware versions --------------------------------------------------
# Items from the same protein family are correlated, and generalization to NEW
# families is the thing we care about. The item-level bootstrap above treats
# every variant as independent, so on family-structured data its intervals are
# too narrow. Use these instead: they resample whole families.

MIN_GROUPS_WARN = 5


def _groups_to_indices(groups):
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    if len(uniq) < 2:
        raise ValueError("cluster bootstrap needs at least 2 groups")
    if len(uniq) < MIN_GROUPS_WARN:
        warnings.warn(
            f"only {len(uniq)} groups: a family-level interval this thin is unreliable",
            stacklevel=3,
        )
    return uniq, {g: np.flatnonzero(groups == g) for g in uniq}


def _draw(rng, uniq, idx_of):
    picked = rng.choice(uniq, size=len(uniq), replace=True)
    return np.concatenate([idx_of[g] for g in picked])


def cluster_bootstrap_ci(metric, y_true, y_score, groups, n_boot=2000, alpha=0.05, seed=0):
    """Percentile CI for metric(y, s), resampling whole groups (e.g. families)."""
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y_true), np.asarray(y_score)
    uniq, idx_of = _groups_to_indices(groups)
    vals = []
    for _ in range(n_boot):
        idx = _draw(rng, uniq, idx_of)
        try:
            vals.append(metric(y[idx], s[idx]))
        except ValueError:  # resample with one class only
            continue
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(metric(y, s)), float(lo), float(hi)


def cluster_paired_bootstrap_diff(metric, y_true, score_a, score_b, groups,
                                  n_boot=2000, alpha=0.05, seed=0):
    """CI for metric(A) - metric(B), resampling the same groups for both."""
    rng = np.random.default_rng(seed)
    y, a, b = map(np.asarray, (y_true, score_a, score_b))
    uniq, idx_of = _groups_to_indices(groups)
    diffs = []
    for _ in range(n_boot):
        idx = _draw(rng, uniq, idx_of)
        try:
            diffs.append(metric(y[idx], a[idx]) - metric(y[idx], b[idx]))
        except ValueError:
            continue
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(metric(y, a) - metric(y, b)), float(lo), float(hi)


def per_group_metric(metric, y_true, y_score, groups):
    """Metric computed inside each group; groups with one class are skipped."""
    y, s, g = np.asarray(y_true), np.asarray(y_score), np.asarray(groups)
    out = {}
    for k in np.unique(g):
        m = g == k
        try:
            out[k.item()] = metric(y[m], s[m])
        except ValueError:
            continue
    return out
