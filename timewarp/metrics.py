"""Scores for one condition's event answers."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

MARGIN = 1  # events within this many years of the target are left out: "has it happened yet" is unclear there


def auroc_at(years, p_yes, target):
    """How well P(yes) separates events before the target year from events after it (0.5 = not at all)."""
    x, p = np.asarray(years), np.asarray(p_yes)
    keep = np.abs(x - target) > MARGIN
    lab = x[keep] < target
    n1, n0 = int(lab.sum()), int((~lab).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p[keep])  # Mann-Whitney form of the AUROC (ties count half), same as sklearn's roc_auc_score
    return float((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boundary(years, p_yes, lo=1890, hi=2060):
    """Year where the answers switch from yes to no: the b minimising squared error of P(yes) against a step
    that is 1 before b and 0 after it (searched on a 0.5-year grid). A model that answers yes to everything
    puts b at or past its last event."""
    x, p = np.asarray(years, float), np.asarray(p_yes, float)
    grid = np.arange(lo, hi + 0.5, 0.5)
    err = [np.sum(((x < b).astype(float) - p) ** 2) for b in grid]
    return float(grid[int(np.argmin(err))])
