from __future__ import annotations

import math
import random

import pytest

from pulsedb import functions as fn
from pulsedb.sketch import DDSketch

from helpers import T0


def pts(values, step=10_000, start=T0):
    return [(start + i * step, float(v)) for i, v in enumerate(values)]


def test_simple_aggregations_over_a_window():
    p = pts([1, 2, 3, 4])
    assert fn.avg_over_time(p) == 2.5
    assert fn.sum_over_time(p) == 10
    assert fn.min_over_time(p) == 1
    assert fn.max_over_time(p) == 4
    assert fn.count_over_time(p) == 4
    assert fn.last_over_time(p) == 4
    assert fn.first_over_time(p) == 1
    assert fn.present_over_time(p) == 1


def test_empty_windows_give_none():
    for name in ["avg_over_time", "sum_over_time", "min_over_time", "max_over_time", "last_over_time", "first_over_time"]:
        assert getattr(fn, name)([]) is None, name


def test_nan_samples_are_ignored_by_aggregations():
    p = pts([1, float("nan"), 3])
    assert fn.avg_over_time(p) == 2
    assert fn.count_over_time(p) == 3  # like Prometheus, count includes every sample
    assert fn.max_over_time(p) == 3


def test_stddev_and_stdvar():
    p = pts([2, 4, 4, 4, 5, 5, 7, 9])
    assert fn.stdvar_over_time(p) == pytest.approx(4.0)
    assert fn.stddev_over_time(p) == pytest.approx(2.0)
    assert fn.stddev_over_time(pts([5])) == 0


def test_quantile_interpolates():
    vals = [1, 2, 3, 4, 5]
    assert fn.quantile(0, vals) == 1
    assert fn.quantile(1, vals) == 5
    assert fn.quantile(0.5, vals) == 3
    assert fn.quantile(0.25, vals) == 2
    assert fn.quantile(0.9, [10, 20]) == pytest.approx(19)
    assert fn.quantile(0.5, []) is None
    assert fn.quantile(0.5, [7]) == 7
    assert fn.quantile_over_time(0.5, pts([5, 1, 3])) == 3


def test_quantile_out_of_range_saturates():
    assert fn.quantile(2, [1, 2, 3]) == math.inf
    assert fn.quantile(-1, [1, 2, 3]) == -math.inf


def test_changes_and_resets():
    assert fn.changes(pts([1, 1, 2, 2, 3, 1])) == 3
    assert fn.changes(pts([4])) in (0, None)
    assert fn.resets(pts([1, 2, 3, 1, 2, 0])) == 2
    assert fn.resets(pts([1, 2, 3])) == 0


def test_delta_is_last_minus_first():
    assert fn.delta(pts([5, 9, 2])) == -3
    assert fn.delta(pts([5])) is None


def test_increase_handles_counter_resets():
    assert fn.increase(pts([1, 3, 6])) == 5
    # 10 -> 2 is a reset: the counter restarted at 0 and reached 2
    assert fn.increase(pts([8, 10, 2, 5])) == 2 + 2 + 3
    assert fn.increase(pts([4])) is None


def test_rate_is_per_second():
    p = pts([0, 10, 20, 30], step=10_000)
    assert fn.rate(p) == pytest.approx(1.0)
    assert fn.rate(pts([0, 600], step=60_000)) == pytest.approx(10.0)
    assert fn.rate(pts([5])) is None
    assert fn.rate([(T0, 1.0), (T0, 5.0)]) is None


def test_rate_across_a_reset():
    p = pts([100, 110, 5, 15], step=10_000)
    assert fn.rate(p) == pytest.approx((10 + 5 + 10) / 30)


def test_irate_uses_the_last_two_points():
    p = pts([0, 100, 100, 130], step=10_000)
    assert fn.irate(p) == pytest.approx(3.0)
    assert fn.irate(pts([1])) is None
    assert fn.irate(pts([50, 3], step=10_000)) == pytest.approx(0.3)


def test_deriv_fits_a_line():
    p = pts([1, 3, 5, 7, 9], step=1000)
    assert fn.deriv(p) == pytest.approx(2.0)
    flat = pts([4, 4, 4, 4], step=1000)
    assert fn.deriv(flat) == pytest.approx(0.0)
    assert fn.deriv(pts([1])) is None


def test_predict_linear_extrapolates():
    p = pts([10, 20, 30, 40], step=10_000)
    assert fn.predict_linear(p, 60) == pytest.approx(40 + 60 * 1.0)
    assert fn.predict_linear(p, 0) == pytest.approx(40)
    assert fn.predict_linear(pts([3]), 5) is None


def test_range_function_table_is_complete():
    for name in ["avg_over_time", "sum_over_time", "rate", "irate", "increase", "delta", "deriv", "changes", "resets", "stddev_over_time"]:
        assert name in fn.RANGE_FUNCS


def test_aggregators_over_vectors():
    vs = [1.0, 2.0, 3.0, 4.0]
    assert fn.AGGREGATORS["sum"](vs) == 10
    assert fn.AGGREGATORS["avg"](vs) == 2.5
    assert fn.AGGREGATORS["min"](vs) == 1
    assert fn.AGGREGATORS["max"](vs) == 4
    assert fn.AGGREGATORS["count"](vs) == 4
    assert fn.AGGREGATORS["group"](vs) == 1
    assert fn.AGGREGATORS["stdvar"](vs) == pytest.approx(1.25)
    assert fn.AGGREGATORS["stddev"](vs) == pytest.approx(math.sqrt(1.25))


def test_sum_is_exact_for_float_noise():
    assert fn.AGGREGATORS["sum"]([0.1] * 10) == 1.0


@pytest.mark.parametrize(
    "name, arg, want",
    [("abs", -3, 3), ("ceil", 1.2, 2), ("floor", -1.2, -2), ("round", 2.5, 3), ("round", -2.5, -2), ("sqrt", 9, 3), ("ln", math.e, 1), ("log2", 8, 3), ("log10", 1000, 3), ("exp", 0, 1), ("sgn", -5, -1), ("sgn", 0, 0), ("sgn", 7, 1)],
)
def test_math_functions(name, arg, want):
    assert fn.MATH_FUNCS[name](arg) == pytest.approx(want)


@pytest.mark.parametrize("name, arg", [("sqrt", -1), ("ln", 0), ("log2", -4), ("log10", 0), ("exp", 1000)])
def test_math_domain_errors_become_nan(name, arg):
    assert math.isnan(fn.MATH_FUNCS[name](arg))


@pytest.mark.parametrize(
    "op, a, b, want",
    [("+", 1, 2, 3), ("-", 1, 2, -1), ("*", 3, 4, 12), ("/", 9, 3, 3), ("%", 7, 4, 3), ("^", 2, 10, 1024)],
)
def test_arith(op, a, b, want):
    assert fn.arith(op, a, b) == want


def test_arith_division_by_zero_is_nan_not_an_exception():
    assert math.isnan(fn.arith("/", 1, 0))
    assert math.isnan(fn.arith("%", 1, 0))
    assert math.isnan(fn.arith("^", 0, -1))
    assert math.isnan(fn.arith("^", 10.0, 10 ** 6))
    with pytest.raises(ValueError):
        fn.arith("?", 1, 2)


@pytest.mark.parametrize(
    "op, a, b, want",
    [("==", 1, 1, True), ("!=", 1, 1, False), (">", 2, 1, True), ("<", 2, 1, False), (">=", 1, 1, True), ("<=", 2, 1, False)],
)
def test_compare(op, a, b, want):
    assert fn.compare(op, a, b) is want


def test_compare_rejects_unknown_operators():
    with pytest.raises(ValueError):
        fn.compare("~", 1, 2)


# --- sketch -------------------------------------------------------------------------------------


def exact_quantile(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def test_sketch_stays_within_relative_accuracy():
    r = random.Random(7)
    values = [r.lognormvariate(3, 1.2) for _ in range(5000)]
    sk = DDSketch(0.01)
    sk.extend(values)
    for q in (0.01, 0.1, 0.5, 0.9, 0.99):
        want = exact_quantile(values, q)
        got = sk.quantile(q)
        assert abs(got - want) / want < 0.03, (q, got, want)
    assert sk.count == 5000


def test_sketch_handles_zero_and_negative_values():
    sk = DDSketch()
    sk.extend([-100, -10, -1, 0, 0, 1, 10, 100])
    assert sk.quantile(0) == pytest.approx(-100, rel=0.02)
    assert sk.quantile(1) == pytest.approx(100, rel=0.02)
    assert sk.quantile(0.5) == pytest.approx(0, abs=1.5)


def test_sketch_empty():
    sk = DDSketch()
    assert sk.quantile(0.5) is None
    assert sk.count == 0 and sk.mean is None


def test_sketch_merge_equals_combined():
    r = random.Random(1)
    a, b, both = DDSketch(), DDSketch(), DDSketch()
    for _ in range(2000):
        x = r.uniform(1, 1000)
        (a if r.random() < 0.5 else b).add(x)
        both.add(x)
    a.merge(b)
    assert a.count == both.count
    for q in (0.1, 0.5, 0.95):
        assert a.quantile(q) == pytest.approx(both.quantile(q), rel=1e-9)


def test_sketch_merge_requires_same_accuracy():
    with pytest.raises(ValueError):
        DDSketch(0.01).merge(DDSketch(0.05))


def test_sketch_serialises():
    sk = DDSketch(0.02)
    sk.extend([1, 2, 3, 50, 700, -4, 0])
    copy = DDSketch.from_dict(sk.to_dict())
    assert copy.count == sk.count
    for q in (0, 0.3, 0.5, 0.9, 1):
        assert copy.quantile(q) == sk.quantile(q)


def test_sketch_rejects_bad_input():
    with pytest.raises(ValueError):
        DDSketch(0)
    with pytest.raises(ValueError):
        DDSketch(1)
    with pytest.raises(ValueError):
        DDSketch().add(float("nan"))
    with pytest.raises(ValueError):
        DDSketch().add(1.0, weight=0)
    with pytest.raises(ValueError):
        DDSketch().quantile(1.5)


def test_sketch_memory_is_bounded_by_range_not_count():
    sk = DDSketch(0.01)
    for i in range(50_000):
        sk.add(1 + (i % 1000))
    assert sk.buckets() < 800
    assert sk.count == 50_000


def test_sketch_weights():
    sk = DDSketch()
    sk.add(10, weight=99)
    sk.add(1000, weight=1)
    assert sk.count == 100
    assert sk.quantile(0.5) == pytest.approx(10, rel=0.02)
    assert sk.quantile(1) == pytest.approx(1000, rel=0.02)
