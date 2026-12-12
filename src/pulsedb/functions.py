"""Functions over a window of points (range functions) and over groups of samples (aggregators)."""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .model import Point


def _values(points: Sequence[Point]) -> List[float]:
    return [v for _, v in points if not math.isnan(v)]


def avg_over_time(points: Sequence[Point]) -> Optional[float]:
    vs = _values(points)
    return sum(vs) / len(vs) if vs else None


def sum_over_time(points: Sequence[Point]) -> Optional[float]:
    vs = _values(points)
    return math.fsum(vs) if vs else None


def min_over_time(points: Sequence[Point]) -> Optional[float]:
    vs = _values(points)
    return min(vs) if vs else None


def max_over_time(points: Sequence[Point]) -> Optional[float]:
    vs = _values(points)
    return max(vs) if vs else None


def count_over_time(points: Sequence[Point]) -> Optional[float]:
    return float(len(points)) if points else None


def last_over_time(points: Sequence[Point]) -> Optional[float]:
    return points[-1][1] if points else None


def first_over_time(points: Sequence[Point]) -> Optional[float]:
    return points[0][1] if points else None


def present_over_time(points: Sequence[Point]) -> Optional[float]:
    return 1.0 if points else None


def stdvar_over_time(points: Sequence[Point]) -> Optional[float]:
    vs = _values(points)
    if not vs:
        return None
    mean = sum(vs) / len(vs)
    return sum((v - mean) ** 2 for v in vs) / len(vs)


def stddev_over_time(points: Sequence[Point]) -> Optional[float]:
    var = stdvar_over_time(points)
    return None if var is None else math.sqrt(var)


def quantile(q: float, values: Sequence[float]) -> Optional[float]:
    """Linear-interpolated quantile of a list of numbers (q in 0..1). q outside 0..1 gives -inf/+inf."""
    vs = sorted(v for v in values if not math.isnan(v))
    if not vs:
        return None
    if q < 0:
        return -math.inf
    if q > 1:
        return math.inf
    rank = q * (len(vs) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return vs[lo]
    return vs[lo] + (vs[hi] - vs[lo]) * (rank - lo)


def quantile_over_time(q: float, points: Sequence[Point]) -> Optional[float]:
    return quantile(q, [v for _, v in points])


def changes(points: Sequence[Point]) -> Optional[float]:
    if not points:
        return None
    n = 0
    for i in range(1, len(points)):
        a, b = points[i - 1][1], points[i][1]
        if a != b and not (math.isnan(a) and math.isnan(b)):
            n += 1
    return float(n)


def resets(points: Sequence[Point]) -> Optional[float]:
    if not points:
        return None
    return float(sum(1 for i in range(1, len(points)) if points[i][1] < points[i - 1][1]))


def delta(points: Sequence[Point]) -> Optional[float]:
    if len(points) < 2:
        return None
    return points[-1][1] - points[0][1]


def increase(points: Sequence[Point]) -> Optional[float]:
    """Total growth of a counter, treating a decrease as a reset to zero."""
    if len(points) < 2:
        return None
    total = 0.0
    for i in range(1, len(points)):
        d = points[i][1] - points[i - 1][1]
        total += d if d >= 0 else points[i][1]
    return total


def rate(points: Sequence[Point]) -> Optional[float]:
    """Per-second increase of a counter over the window."""
    inc = increase(points)
    if inc is None:
        return None
    span = (points[-1][0] - points[0][0]) / 1000.0
    return inc / span if span > 0 else None


def irate(points: Sequence[Point]) -> Optional[float]:
    """Per-second rate between the last two points."""
    if len(points) < 2:
        return None
    (t0, v0), (t1, v1) = points[-2], points[-1]
    span = (t1 - t0) / 1000.0
    if span <= 0:
        return None
    d = v1 - v0
    return (d if d >= 0 else v1) / span


def deriv(points: Sequence[Point]) -> Optional[float]:
    """Slope of the least-squares line through the points, per second."""
    if len(points) < 2:
        return None
    t0 = points[0][0]
    xs = [(t - t0) / 1000.0 for t, _ in points]
    ys = [v for _, v in points]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def predict_linear(points: Sequence[Point], seconds: float) -> Optional[float]:
    """Where the least-squares line through the points will be `seconds` after the last point."""
    if len(points) < 2:
        return None
    slope = deriv(points)
    if slope is None:
        return None
    t0 = points[0][0]
    xs = [(t - t0) / 1000.0 for t, _ in points]
    ys = [v for _, v in points]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    intercept = my - slope * mx
    return intercept + slope * (xs[-1] + seconds)


#: range functions taking only the points
RANGE_FUNCS: Dict[str, Callable[[Sequence[Point]], Optional[float]]] = {
    "avg_over_time": avg_over_time,
    "sum_over_time": sum_over_time,
    "min_over_time": min_over_time,
    "max_over_time": max_over_time,
    "count_over_time": count_over_time,
    "last_over_time": last_over_time,
    "first_over_time": first_over_time,
    "present_over_time": present_over_time,
    "stddev_over_time": stddev_over_time,
    "stdvar_over_time": stdvar_over_time,
    "changes": changes,
    "resets": resets,
    "delta": delta,
    "increase": increase,
    "rate": rate,
    "irate": irate,
    "deriv": deriv,
}

#: aggregators over one number per series
def _agg_sum(vs: List[float]) -> float:
    return math.fsum(vs)


def _agg_avg(vs: List[float]) -> float:
    return math.fsum(vs) / len(vs)


def _agg_stddev(vs: List[float]) -> float:
    m = math.fsum(vs) / len(vs)
    return math.sqrt(math.fsum((v - m) ** 2 for v in vs) / len(vs))


def _agg_stdvar(vs: List[float]) -> float:
    m = math.fsum(vs) / len(vs)
    return math.fsum((v - m) ** 2 for v in vs) / len(vs)


AGGREGATORS: Dict[str, Callable[[List[float]], float]] = {
    "sum": _agg_sum,
    "avg": _agg_avg,
    "min": min,
    "max": max,
    "count": lambda vs: float(len(vs)),
    "group": lambda vs: 1.0,
    "stddev": _agg_stddev,
    "stdvar": _agg_stdvar,
}

#: aggregators taking a leading parameter
PARAM_AGGREGATORS = {"quantile", "topk", "bottomk"}

#: elementwise math on a value
MATH_FUNCS: Dict[str, Callable[[float], float]] = {
    "abs": abs,
    "ceil": lambda v: float(math.ceil(v)),
    "floor": lambda v: float(math.floor(v)),
    "round": lambda v: float(math.floor(v + 0.5)),
    "sqrt": lambda v: math.sqrt(v) if v >= 0 else math.nan,
    "ln": lambda v: math.log(v) if v > 0 else math.nan,
    "log2": lambda v: math.log2(v) if v > 0 else math.nan,
    "log10": lambda v: math.log10(v) if v > 0 else math.nan,
    "exp": lambda v: math.exp(v) if v < 700 else math.nan,
    "sgn": lambda v: float((v > 0) - (v < 0)),
}


def compare(op: str, a: float, b: float) -> bool:
    if op == "==":
        return a == b
    if op == "!=":
        return a != b
    if op == ">":
        return a > b
    if op == "<":
        return a < b
    if op == ">=":
        return a >= b
    if op == "<=":
        return a <= b
    raise ValueError(op)


def arith(op: str, a: float, b: float) -> float:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return a / b if b != 0 else math.nan
    if op == "%":
        return math.fmod(a, b) if b != 0 else math.nan
    if op == "^":
        try:
            return a ** b
        except (OverflowError, ZeroDivisionError):
            return math.nan
    raise ValueError(op)
