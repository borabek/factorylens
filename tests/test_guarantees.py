"""The four propositions of report Section 4.5, checked by simulation."""

import numpy as np
import pytest
from scipy import stats

from factorylens import guarantees
from factorylens.fusion import Reference, running_median


def beyond(validation: np.ndarray, values: np.ndarray) -> np.ndarray:
    """u > 0 as the fusion computes it: z-score above the worst validation z-score."""
    ref = Reference.fit(validation)
    return ref.z(values) - ref.worst > 0


def test_one_part_is_beyond_with_probability_one_over_n_plus_one():
    rng = np.random.default_rng(0)
    n, trials = 22, 40000
    hits = sum(beyond(rng.normal(size=n), rng.normal(size=1))[0] for _ in range(trials))
    assert hits / trials == pytest.approx(guarantees.part_bound(n), abs=0.004)


def test_two_signals_stay_within_the_union_bound():
    rng = np.random.default_rng(1)
    n, trials = 22, 20000
    hits = 0
    for _ in range(trials):
        val, part = rng.normal(size=(n, 2)), rng.normal(size=(1, 2))
        hits += beyond(val[:, 0], part[:, 0])[0] or beyond(val[:, 1], part[:, 1])[0]
    assert hits / trials <= guarantees.part_bound(n, 2) + 0.005


@pytest.mark.parametrize("n,m,k", [(10, 6, 1), (10, 6, 3), (22, 16, 8), (5, 4, 4)])
def test_exceed_probability_is_exact_for_one_signal(n, m, k):
    rng = np.random.default_rng(n + m + k)
    trials = 40000
    values = rng.normal(size=(trials, n + m))
    above = (values[:, n:] > values[:, :n].max(axis=1, keepdims=True)).sum(axis=1)
    expected = guarantees.exceed_probability(n, m, k)
    assert (above >= k).mean() == pytest.approx(expected, abs=4 * np.sqrt(expected / trials) + 1e-3)


def test_window_median_stays_within_its_bound():
    rng = np.random.default_rng(2)
    n, m, trials = 10, 16, 40000
    hits = 0
    for _ in range(trials):
        val, window = rng.normal(size=n), rng.normal(size=m)
        u = Reference.fit(val).z(window) - Reference.fit(val).worst
        hits += np.median(u) > 0
    assert hits / trials <= guarantees.window_bound(n, m) + 0.001


def test_window_bound_is_far_below_the_single_part_bound():
    assert guarantees.window_bound(22) < 1e-3 < guarantees.part_bound(22)
    assert guarantees.window_bound(22, signals=2) < guarantees.part_bound(22, 2)
    with pytest.raises(ValueError):
        guarantees.window_bound(22, 15)


def test_running_median_window_matches_the_median_rule():
    values, order = np.arange(20.0), np.arange(20)
    med = running_median(values, 16, order)
    assert med[15] == np.median(values[:16])


def test_relative_form_is_the_same_health():
    rng = np.random.default_rng(3)
    val, test = rng.gamma(4.0, size=30), rng.gamma(4.0, size=50)
    ref = Reference.fit(val)
    cv = (ref.std - 1e-12) / ref.mean
    u = guarantees.relative_health(test / ref.mean, cv, ref.worst)
    np.testing.assert_allclose(u, ref.z(test) - ref.worst, rtol=1e-9, atol=1e-9)
    # exactly at the needed lift the part sits on the edge
    edge = 1 + guarantees.lift_needed(cv, ref.worst)
    assert guarantees.relative_health(np.array([edge]), cv, ref.worst)[0] == pytest.approx(0.0)


def test_one_sided_distance_sees_only_upward_shifts():
    rng = np.random.default_rng(4)
    p = rng.normal(size=2000)
    assert guarantees.one_sided_kolmogorov(p, rng.normal(-1.0, size=2000)) < 0.03
    assert guarantees.one_sided_kolmogorov(p, rng.normal(1.0, size=2000)) > 0.3


def test_shift_bound_holds_for_an_upward_shift():
    rng = np.random.default_rng(5)
    n, trials, shift = 22, 20000, 0.5
    hits = sum(beyond(rng.normal(size=n), rng.normal(shift, size=1))[0] for _ in range(trials))
    # exact D+ between N(0, 1) and N(0.5, 1): the largest gap of the two normal CDFs
    d_plus = stats.norm.cdf(shift / 2) - stats.norm.cdf(-shift / 2)
    assert guarantees.part_bound(n) < hits / trials <= guarantees.part_bound(n) + d_plus
