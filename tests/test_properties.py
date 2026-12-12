"""Randomised checks that compare the engine against a plain-Python model."""
from __future__ import annotations

import math
import random

import pytest

from pulsedb import functions as fn
from pulsedb.durable import Durable
from pulsedb.encoding import decode, encode
from pulsedb.errors import PulseError
from pulsedb.index import Matcher
from pulsedb.query import Engine, parse
from pulsedb.series import Series
from pulsedb.store import Store

from helpers import T0


class ModelStore:
    """The simplest possible time-series store: a dict of dicts."""

    def __init__(self):
        self.data = {}

    def write(self, key, ts, v):
        self.data.setdefault(key, {})[ts] = v

    def select(self, key, lo, hi):
        return sorted((t, v) for t, v in self.data.get(key, {}).items() if lo <= t <= hi)


@pytest.mark.parametrize("seed", range(10))
def test_store_matches_a_dict_model(seed):
    r = random.Random(seed)
    st = Store(chunk_size=r.choice([2, 5, 16, 120]))
    model = ModelStore()
    keys = [("m", {"k": str(i)}) for i in range(4)]
    # writes arrive in time order per series, with occasional replacements of the newest point
    last = {i: T0 for i in range(4)}
    for _ in range(600):
        i = r.randrange(4)
        name, labels = keys[i]
        if r.random() < 0.1:
            ts = last[i]
        else:
            last[i] += r.choice([1, 1000, 10_000, 15_000])
            ts = last[i]
        v = round(r.gauss(0, 100), 3)
        # replacing a point that is already sealed into a chunk is refused, so only model accepted writes
        if st.write(name, labels, ts, v, strict=False) != "out_of_order":
            model.write(i, ts, v)
    for _ in range(40):
        i = r.randrange(4)
        lo = T0 + r.randrange(0, 2_000_000)
        hi = lo + r.randrange(0, 4_000_000)
        got = st.select("m", [Matcher("k", "=", str(i))], lo, hi)
        want = model.select(i, lo, hi)
        assert (got[0].points if got else []) == want


@pytest.mark.parametrize("seed", range(10))
def test_series_range_and_latest_before_match_a_list_model(seed):
    r = random.Random(100 + seed)
    s = Series(chunk_size=r.choice([2, 7, 30]))
    pts = []
    t = T0
    for _ in range(r.randrange(1, 200)):
        t += r.randrange(1, 5000)
        v = r.random()
        s.append(t, v)
        pts.append((t, v))
    for _ in range(50):
        lo = T0 + r.randrange(0, 600_000)
        hi = lo + r.randrange(0, 300_000)
        assert s.range(lo, hi) == [p for p in pts if lo <= p[0] <= hi]
        at = T0 + r.randrange(0, 900_000)
        look = r.randrange(1, 100_000)
        cands = [p for p in pts if at - look <= p[0] <= at]
        assert s.latest_before(at, look) == (cands[-1] if cands else None)


@pytest.mark.parametrize("seed", range(8))
def test_drop_before_matches_a_list_model(seed):
    r = random.Random(200 + seed)
    s = Series(chunk_size=r.choice([3, 10]))
    pts = [(T0 + i * 1000, float(i)) for i in range(r.randrange(5, 120))]
    for p in pts:
        s.append(*p)
    cut = T0 + r.randrange(0, len(pts) * 1000 + 5000)
    removed = s.drop_before(cut)
    keep = [p for p in pts if p[0] >= cut]
    assert removed == len(pts) - len(keep)
    assert list(s.iter_all()) == keep


def random_expression(r, depth=0):
    metrics = ["a", "b"]
    funcs = ["rate", "avg_over_time", "max_over_time", "increase", "delta"]
    if depth > 2 or r.random() < 0.3:
        return r.choice(["1", "2.5", "10"])
    k = r.random()
    if k < 0.3:
        return f"{r.choice(funcs)}({r.choice(metrics)}[{r.choice([30, 60, 120])}s])"
    if k < 0.5:
        return f"{r.choice(['sum', 'avg', 'max', 'min', 'count'])}({random_vector(r)})"
    op = r.choice(["+", "-", "*", "/", ">", "<"])
    return f"({random_expression(r, depth + 1)} {op} {random_expression(r, depth + 1)})"


def random_vector(r):
    return r.choice(["a", "b", 'a{h="x"}', "rate(a[1m])", "avg_over_time(b[2m])"])


@pytest.mark.parametrize("seed", range(12))
def test_random_expressions_parse_run_and_agree_between_instant_and_range(seed):
    r = random.Random(300 + seed)
    st = Store()
    for h in ("x", "y"):
        for i in range(80):
            st.write("a", {"h": h}, T0 + i * 10_000, float(i * (1 if h == "x" else 2)))
            st.write("b", {"h": h}, T0 + i * 10_000, float((i * 7) % 11))
    eng = Engine(st)
    for _ in range(15):
        q = random_expression(r)
        ast = parse(q)
        end = T0 + 700_000
        try:
            rng = eng.range(ast, T0 + 300_000, end, 60_000)
        except PulseError:
            continue
        for series in rng:
            for ts, v in series.points:
                inst = eng.instant(ast, ts)
                if isinstance(inst, float):
                    assert inst == pytest.approx(v)
                else:
                    assert {s.labels: s.value for s in inst}[series.labels] == pytest.approx(v)
                assert not math.isnan(v)


def test_the_parser_never_crashes_on_garbage():
    r = random.Random(1)
    alphabet = list('abcrate(){}[]"=~!<>+-*/%^, 0123456789.smhd_\\\'#:') + ["sum", "by", "offset", "topk"]
    for _ in range(3000):
        text = "".join(r.choice(alphabet) for _ in range(r.randrange(0, 30)))
        try:
            parse(text)
        except PulseError:
            pass


@pytest.mark.parametrize("seed", range(6))
def test_sum_of_rates_equals_rate_of_sums_for_aligned_counters(seed):
    r = random.Random(400 + seed)
    st = Store()
    totals = {h: 0.0 for h in "abc"}
    for i in range(60):
        for h in totals:
            totals[h] += r.randrange(0, 50)
            st.write("c", {"h": h}, T0 + i * 10_000, totals[h])
    eng = Engine(st)
    now = T0 + 590_000
    total_rate = eng.instant("sum(rate(c[5m]))", now)[0].value
    individual = sum(s.value for s in eng.instant("rate(c[5m])", now))
    assert total_rate == pytest.approx(individual)


@pytest.mark.parametrize("seed", range(6))
def test_log_replay_reproduces_the_store_exactly(tmp_path, seed):
    r = random.Random(500 + seed)
    st = Store(chunk_size=r.choice([4, 20]))
    d = Durable(st, str(tmp_path)).open()
    t = T0
    for i in range(300):
        t += r.randrange(1, 20_000)
        st.write("m", {"k": str(r.randrange(3))}, t, round(r.random() * 1000, 4), strict=False)
        if r.random() < 0.02:
            d.snapshot()
    d.close()

    def dump(s):
        return {ref.key: list(s.get(ref.name, ref.as_dict(with_name=False)).iter_all()) for ref in s.series_refs()}

    st2 = Store(chunk_size=7)
    Durable(st2, str(tmp_path)).open().close()
    assert dump(st2) == dump(st)


def test_compression_is_lossless_for_float_edge_cases():
    values = [0.0, -0.0, 5e-324, 1.7976931348623157e308, -1.7976931348623157e308, 1.0, 1.0000000000000002, 0.1, 0.2, 0.30000000000000004]
    pts = [(T0 + i, v) for i, v in enumerate(values * 5)]
    out = decode(encode(pts), len(pts))
    assert [math.copysign(1, v) for _, v in out] == [math.copysign(1, v) for _, v in pts]
    assert out == pts


def test_quantile_matches_numpy_style_linear_interpolation():
    r = random.Random(9)
    for _ in range(100):
        vals = [r.random() * 100 for _ in range(r.randrange(1, 40))]
        q = r.random()
        s = sorted(vals)
        pos = q * (len(s) - 1)
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        want = s[lo] + (s[hi] - s[lo]) * (pos - lo)
        assert fn.quantile(q, vals) == pytest.approx(want)
