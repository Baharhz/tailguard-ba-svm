"""Cost-sensitive diagnostic loss and two empirical upper-tail estimators."""
from __future__ import annotations

import math
import numpy as np


def diagnostic_loss(y_true: np.ndarray, y_pred: np.ndarray,
                    false_negative_cost: float = 0.70,
                    false_positive_cost: float = 0.30) -> float:
    """c_FN * FNR + c_FP * FPR, with class-specific rate denominators."""
    truth = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    if truth.shape != pred.shape:
        raise ValueError("Shapes of predictions and targets must agree")
    positives, negatives = truth == 1, truth == 0
    if not positives.any() or not negatives.any():
        raise ValueError("Each validation split must include both classes")
    fnr = float(np.mean(pred[positives] == 0))
    fpr = float(np.mean(pred[negatives] == 1))
    return false_negative_cost * fnr + false_positive_cost * fpr


def upper_tail_risk(losses: np.ndarray | list[float], alpha: float = 0.75,
                    estimator: str = "exact") -> float:
    """Compute upper-tail risk (smaller is better).

    estimator='topk' reproduces the PAPER'S IMPLEMENTATION DESCRIPTION:
    average the ceil((1-alpha)*R) largest losses (R=6 -> top 2).

    estimator='exact' solves the empirical Rockafellar-Uryasev CVaR equation:
    (largest 1.5 losses for R=6, alpha=.75), using fractional weight.

    These are NOT mathematically identical for R=6, alpha=.75.
    """
    x = np.asarray(losses, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Losses must be a nonempty finite 1-D array")
    if not 0 <= alpha < 1:
        raise ValueError("alpha must satisfy 0 <= alpha < 1")
    if estimator not in {"topk", "exact"}:
        raise ValueError("estimator must be topk or exact")
    tail_mass = (1.0 - alpha) * x.size
    descending = np.sort(x)[::-1]
    if estimator == "topk":
        return float(descending[:math.ceil(tail_mass - 1e-12)].mean())
    whole = int(math.floor(tail_mass + 1e-12))
    fractional = max(0.0, tail_mass - whole)
    numerator = float(descending[:whole].sum())
    if fractional > 1e-12:
        numerator += fractional * float(descending[whole])
    return numerator / tail_mass


def dominates(a: tuple[float, float], b: tuple[float, float], eps: float = 1e-12) -> bool:
    """Minimization dominance with a small floating-point tolerance."""
    return (a[0] <= b[0] + eps and a[1] <= b[1] + eps
            and (a[0] < b[0] - eps or a[1] < b[1] - eps))


def normalized_utilities(objectives: np.ndarray, risk_weight: float = .8) -> np.ndarray:
    """Fixed 80:20 risk-to-sparsity compromise after archive normalization."""
    objectives = np.asarray(objectives, dtype=float)
    lo = objectives.min(axis=0)
    span = objectives.max(axis=0) - lo
    norm = np.divide(objectives - lo, span, out=np.zeros_like(objectives), where=span > 1e-12)
    return risk_weight * norm[:, 0] + (1 - risk_weight) * norm[:, 1]


def expected_calibration_error(y_true: np.ndarray, probability: np.ndarray,
                               bins: int = 10) -> float:
    """Ten equally spaced confidence bins on the malignant probability."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    ids = np.minimum(np.searchsorted(edges, p, side="right") - 1, bins - 1)
    err = 0.0
    for j in range(bins):
        keep = ids == j
        if np.any(keep):
            err += float(np.mean(keep)) * abs(float(np.mean(y[keep]) - np.mean(p[keep])))
    return float(err)
