"""What the health signal guarantees, as plain functions (report Section 4.5).

A sensor's health u is positive when its signal lies beyond every validation part.
Under exchangeability that is a statement about ranks, so the probabilities below
need no model of the signal.
"""

from __future__ import annotations

from math import comb

import numpy as np


def part_bound(n: int, signals: int = 1) -> float:
    """Proposition 1: chance a healthy part lies beyond n validation parts.

    Exact (1/(n+1)) for one signal without ties; a union bound for several.
    """
    return min(1.0, signals / (n + 1))


def exceed_probability(n: int, m: int, k: int, signals: int = 1) -> float:
    """Chance that at least k of m exchangeable parts lie beyond all n validation parts.

    For one signal this is exact: the k largest of n + m values all fall among the m.
    For several signals, k parts beyond the range need ceil(k / signals) of them
    beyond it on one signal, and a union bound over the signals applies.
    """
    if k <= 0:
        return 1.0
    if k > m:
        return 0.0
    j = -(-k // signals)
    return min(1.0, signals * comb(m, j) / comb(n + m, j))


def window_bound(n: int, m: int = 16, signals: int = 1) -> float:
    """Proposition 2: chance the median of a full window of m (even) parts is positive."""
    if m % 2:
        raise ValueError(f"the window must have an even number of parts, got {m}")
    return exceed_probability(n, m, m // 2, signals)


def relative_health(r: np.ndarray, cv: float, worst: float) -> np.ndarray:
    """Proposition 3: u written with r = h / mean and cv = std / mean of the validation parts."""
    return (np.asarray(r) - 1) / cv - worst


def lift_needed(cv: float, worst: float) -> float:
    """Relative lift r - 1 at which u reaches 0: below it a fault is invisible."""
    return cv * worst


def one_sided_kolmogorov(p_sample: np.ndarray, q_sample: np.ndarray) -> float:
    """Proposition 4's D+ = sup_x (F_P(x) - F_Q(x)) between two samples, at least 0."""
    p_sorted, q_sorted = np.sort(p_sample), np.sort(q_sample)
    xs = np.concatenate([p_sorted, q_sorted])
    fp = np.searchsorted(p_sorted, xs, side="right") / len(p_sorted)
    fq = np.searchsorted(q_sorted, xs, side="right") / len(q_sorted)
    return float(max(0.0, (fp - fq).max()))
