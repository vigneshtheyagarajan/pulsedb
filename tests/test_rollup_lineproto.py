from __future__ import annotations

import pytest

from pulsedb.errors import InvalidName, ParseError, PulseError
from pulsedb.index import Matcher
from pulsedb.lineproto import format_line, parse_line, parse_lines, to_millis
from pulsedb.rollup import ROLLUP_FUNCS, RollupRule
from pulsedb.store import Store

from helpers import T0, fill

B = (T0 // 60_000) * 60_000  # a minute boundary at or below T0


# --- line protocol ------------------------------------------------------------------------------


def test_parse_simple_line():
    assert parse_line("cpu,host=a,dc=eu value=0.5 1700000000000") == [("cpu", {"host": "a", "dc": "eu"}, 1_700_000_000_000, 0.5)]


def test_multiple_fields_become_multiple_series():
    got = parse_line("cpu,host=a user=0.3,system=0.1 1000")
    assert [(n, v) for n, _, _, v in got] == [("cpu_user", 0.3), ("cpu_system", 0.1)]
    assert all(t == 1000 and l == {"host": "a"} for _, l, t, _ in got)


def test_no_tags():
    assert parse_line("up value=1 5")[0][1] == {}


def test_integers_booleans_and_exponents():
    vals = {n: v for n, _, _, v in parse_line("m a=12i,b=t,c=false,d=1.5e3,e=-4 1")}
    assert vals == {"m_a": 12.0, "m_b": 1.0, "m_c": 0.0, "m_d": 1500.0, "m_e": -4.0}


def test_escaped_spaces_commas_and_equals():
    name, labels, ts, v = parse_line(r"req,route=/a\ b,note=x\,y\=z value=1 7")[0]
    assert labels == {"route": "/a b", "note": "x,y=z"}


def test_precision_conversion():
    assert to_millis(1_700_000_000, "s") == 1_700_000_000_000
    assert to_millis(1_700_000_000_123_456_789, "ns") == 1_700_000_000_123
    assert to_millis(1_700_000_000_123_456, "us") == 1_700_000_000_123
    assert to_millis(5, "ms") == 5
    assert parse_line("m value=1 10", precision="s")[0][2] == 10_000
    with pytest.raises(ParseError):
        to_millis(1, "h")


def test_missing_timestamp_uses_the_default():
    assert parse_line("m value=1", default_ts=999)[0][2] == 999
    with pytest.raises(ParseError):
        parse_line("m value=1")


def test_extra_whitespace_is_tolerated():
    assert parse_line("  m,a=b   value=1    5  ") == [("m", {"a": "b"}, 5, 1.0)]


@pytest.mark.parametrize(
    "line",
    [
        "",
        "m",
        "m value=1 5 6",
        "m,a value=1 5",
        "m,=b value=1 5",
        "m value 5",
        "m value=x 5",
        "m value=1 abc",
        "m =1 5",
        "m value=inf 5",
        "1bad value=1 5",
        "m,a=b,c value=1 5",
        "m bad-name=1 5",
    ],
)
def test_malformed_lines(line):
    with pytest.raises((ParseError, InvalidName)):
        parse_line(line)


def test_parse_lines_collects_errors_and_continues():
    text = "a value=1 1\n\n# a comment\nbroken\nb value=2 2\nc value=x 3\n"
    samples, errors = parse_lines(text)
    assert [s[0] for s in samples] == ["a", "b"]
    assert [n for n, _ in errors] == [4, 6]


def test_format_line_round_trips():
    for name, labels in [("cpu", {"host": "a b", "dc": "x,y"}), ("m", {}), ("up", {"k": "a=b"})]:
        line = format_line(name, labels, 123, 1.25)
        assert parse_line(line) == [(name, labels, 123, 1.25)]


# --- rollups ------------------------------------------------------------------------------------


def seeded():
    st = Store()
    # three minutes of 10s samples: values 0..17
    fill(st, "cpu", {"host": "a"}, range(18), start=B)
    fill(st, "cpu", {"host": "b"}, [10] * 18, start=B)
    return st


def read(st, name, host):
    return st.select(name, [Matcher("host", "=", host)], 0, 10 ** 15)[0].points


def test_rollup_avg_writes_complete_buckets_only():
    st = seeded()
    r = RollupRule("cpu", 60_000, "avg")
    n = r.run(st, B + 150_000)  # the third bucket is not finished yet
    assert n == 4  # 2 buckets x 2 series
    assert read(st, "cpu:60s:avg", "a") == [(B, 2.5), (B + 60_000, 8.5)]
    assert read(st, "cpu:60s:avg", "b") == [(B, 10.0), (B + 60_000, 10.0)]


def test_rollup_resumes_from_its_watermark():
    st = seeded()
    r = RollupRule("cpu", 60_000, "max")
    r.run(st, B + 120_000)
    assert r.watermark == B + 120_000
    assert r.run(st, B + 120_000) == 0  # nothing new
    assert r.run(st, B + 179_000) == 0  # the next bucket is not done
    assert r.run(st, B + 180_000) == 2
    assert read(st, "cpu:60s:max", "a") == [(B, 5.0), (B + 60_000, 11.0), (B + 120_000, 17.0)]
    assert r.written == 6


@pytest.mark.parametrize(
    "func, want",
    [("avg", 2.5), ("sum", 15.0), ("min", 0.0), ("max", 5.0), ("count", 6.0), ("last", 5.0), ("first", 0.0)],
)
def test_every_rollup_function(func, want):
    st = seeded()
    RollupRule("cpu", 60_000, func).run(st, B + 60_000)
    assert read(st, f"cpu:60s:{func}", "a")[0] == (B, want)


def test_rollup_target_name_and_matchers():
    st = seeded()
    r = RollupRule("cpu", 60_000, "avg", target="cpu_1m", matchers=[Matcher("host", "=", "a")])
    r.run(st, B + 180_000)
    assert st.metric_names() == ["cpu", "cpu_1m"]
    assert len(st.series_refs("cpu_1m")) == 1


def test_rollup_with_no_data_is_a_noop():
    assert RollupRule("nothing", 60_000).run(Store(), T0) == 0


def test_rollup_is_idempotent_when_rerun_from_scratch():
    st = seeded()
    RollupRule("cpu", 60_000, "avg").run(st, B + 180_000)
    again = RollupRule("cpu", 60_000, "avg")
    again.run(st, B + 180_000)
    assert len(read(st, "cpu:60s:avg", "a")) == 3  # rewrote the same timestamps, no duplicates


def test_rollup_validation():
    with pytest.raises(PulseError):
        RollupRule("cpu", 0)
    with pytest.raises(PulseError):
        RollupRule("cpu", 1000, "median")
    with pytest.raises(PulseError):
        RollupRule("cpu", 1000, target="cpu")
    with pytest.raises(InvalidName):
        RollupRule("bad name", 1000)
    assert set(ROLLUP_FUNCS) >= {"avg", "sum", "min", "max", "count", "last", "first"}


def test_rolled_up_series_can_be_queried():
    from pulsedb.query import Engine

    st = seeded()
    RollupRule("cpu", 60_000, "avg").run(st, B + 180_000)
    got = Engine(st).instant("sum(cpu:60s:avg)", B + 120_000)
    assert got[0].value == pytest.approx(14.5 + 10)
