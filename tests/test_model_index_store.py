from __future__ import annotations

import threading

import pytest

from pulsedb.errors import InvalidName, InvalidSample, OutOfOrder, ParseError, SeriesLimit
from pulsedb.index import Index, Matcher
from pulsedb.model import (
    MAX_LABELS,
    SeriesRef,
    format_duration,
    make_labels,
    parse_duration,
    parse_series_key,
    series_key,
    validate_name,
    validate_sample,
)
from pulsedb.store import Store

from helpers import T0, Clock, fill


# --- model --------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["cpu", "cpu_usage", "http.requests", "a:b", "_x", "A1"])
def test_valid_names(name):
    assert validate_name(name) == name


@pytest.mark.parametrize("name", ["", "1abc", "has space", "a-b", "x" * 201, None, 5, "é"])
def test_invalid_names(name):
    with pytest.raises(InvalidName):
        validate_name(name)


def test_labels_are_sorted_and_canonical():
    assert make_labels({"b": "2", "a": "1"}) == (("a", "1"), ("b", "2"))
    assert make_labels(None) == () and make_labels({}) == ()
    assert make_labels({"a": ""}) == ()  # an empty value is no label
    assert make_labels({"a": 5}) == (("a", "5"),)


@pytest.mark.parametrize(
    "labels",
    [{"1a": "x"}, {"a-b": "x"}, {"__name__": "x"}, {"a": "x" * 201}, {"a": "line\nbreak"}, {"": "x"}],
)
def test_invalid_labels(labels):
    with pytest.raises(InvalidName):
        make_labels(labels)


def test_too_many_labels():
    with pytest.raises(InvalidName):
        make_labels({f"l{i}": "v" for i in range(MAX_LABELS + 1)})


def test_validate_sample():
    assert validate_sample(5, 1) == (5, 1.0)
    assert validate_sample(5.0, 2.5) == (5, 2.5)
    assert validate_sample(0, float("nan"))[0] == 0
    for ts, v in [(-1, 1.0), (10 ** 16, 1.0), (1.5, 1.0), ("5", 1.0), (True, 1.0), (5, "x"), (5, float("inf")), (5, None)]:
        with pytest.raises(InvalidSample):
            validate_sample(ts, v)


def test_series_key_round_trip():
    labels = make_labels({"host": "web 1", "path": 'a"b\\c'})
    key = series_key("req", labels)
    assert key == 'req{host="web 1",path="a\\"b\\\\c"}'
    assert parse_series_key(key) == ("req", labels)
    assert parse_series_key("plain") == ("plain", ())
    assert series_key("plain", ()) == "plain"


@pytest.mark.parametrize("text", ['a{b="1"', 'a{b=1}', 'a{b="1" c="2"}', 'a{b}', 'a{b="x}', "bad name{a=\"1\"}"])
def test_bad_series_keys(text):
    with pytest.raises((ParseError, InvalidName)):
        parse_series_key(text)


def test_series_ref_labels():
    ref = SeriesRef(1, "cpu", make_labels({"host": "a"}))
    assert ref.label("host") == "a" and ref.label("nope") is None and ref.label("__name__") == "cpu"
    assert ref.as_dict() == {"host": "a", "__name__": "cpu"}
    assert ref.as_dict(with_name=False) == {"host": "a"}
    assert ref.key == 'cpu{host="a"}'


@pytest.mark.parametrize(
    "text, ms",
    [("500ms", 500), ("30s", 30_000), ("5m", 300_000), ("2h", 7_200_000), ("1d", 86_400_000), ("1w", 604_800_000), ("1h30m", 5_400_000), ("90s", 90_000)],
)
def test_parse_duration(text, ms):
    assert parse_duration(text) == ms


@pytest.mark.parametrize("text", ["", "5", "m", "5x", "5m 3s", "-5m", "1.5h", "5mm"])
def test_bad_durations(text):
    with pytest.raises(ParseError):
        parse_duration(text)


def test_format_duration_inverts_parse():
    for ms in [0, 1, 999, 1000, 61_000, 3_661_000, 90_061_001]:
        assert parse_duration(format_duration(ms)) == ms if ms else format_duration(ms) == "0s"


# --- matchers and index -------------------------------------------------------------------------


def refs():
    out = []
    data = [
        ("cpu", {"host": "web-1", "dc": "eu"}),
        ("cpu", {"host": "web-2", "dc": "us"}),
        ("cpu", {"host": "db-1", "dc": "eu"}),
        ("mem", {"host": "web-1", "dc": "eu"}),
        ("mem", {"host": "web-2"}),
    ]
    for i, (n, l) in enumerate(data, 1):
        out.append(SeriesRef(i, n, make_labels(l)))
    return out


def build_index():
    idx = Index()
    for r in refs():
        idx.add(r)
    return idx


def keys(found):
    return [r.key for r in found]


def test_matcher_operators():
    ref = SeriesRef(1, "cpu", make_labels({"host": "web-1"}))
    assert Matcher("host", "=", "web-1").matches(ref)
    assert not Matcher("host", "=", "web-2").matches(ref)
    assert Matcher("host", "!=", "web-2").matches(ref)
    assert Matcher("host", "=~", "web-.").matches(ref)
    assert not Matcher("host", "=~", "web").matches(ref)  # anchored
    assert Matcher("host", "!~", "db.*").matches(ref)
    assert Matcher("__name__", "=", "cpu").matches(ref)


def test_missing_label_behaves_as_empty():
    ref = SeriesRef(1, "cpu", ())
    assert Matcher("host", "=", "").matches(ref)
    assert Matcher("host", "!=", "x").matches(ref)
    assert not Matcher("host", "=~", ".+").matches(ref)
    assert Matcher("host", "=~", ".*").matches_empty
    assert not Matcher("host", "=", "x").matches_empty


def test_matcher_validation_and_equality():
    with pytest.raises(ParseError):
        Matcher("a", "~", "x")
    with pytest.raises(ParseError):
        Matcher("a", "=~", "(")
    assert Matcher("a", "=", "x") == Matcher("a", "=", "x")
    assert len({Matcher("a", "=", "x"), Matcher("a", "=", "x")}) == 1
    assert "a" in repr(Matcher("a", "=", "x"))


def test_index_select_by_name_and_matchers():
    idx = build_index()
    assert len(idx.select("cpu")) == 3
    assert keys(idx.select("cpu", [Matcher("dc", "=", "eu")])) == ['cpu{dc="eu",host="db-1"}', 'cpu{dc="eu",host="web-1"}']
    assert len(idx.select("cpu", [Matcher("host", "=~", "web-.")])) == 2
    assert len(idx.select("cpu", [Matcher("host", "!=", "web-1")])) == 2
    assert len(idx.select("mem", [Matcher("dc", "=", "")])) == 1  # the series with no dc label
    assert idx.select("nothing") == []
    assert idx.select("cpu", [Matcher("dc", "=", "zz")]) == []


def test_index_select_without_a_name_uses_name_matchers():
    idx = build_index()
    assert len(idx.select(None, [Matcher("host", "=", "web-1")])) == 2
    assert len(idx.select(None, [Matcher("__name__", "=~", "c.*")])) == 3
    assert len(idx.select(None, [])) == 5


def test_index_names_labels_and_values():
    idx = build_index()
    assert idx.names() == ["cpu", "mem"]
    assert idx.label_names() == ["dc", "host"]
    assert idx.label_values("host") == ["db-1", "web-1", "web-2"]
    assert idx.label_values("__name__") == ["cpu", "mem"]
    assert idx.label_values("zzz") == []
    assert len(idx) == 5


def test_index_remove_cleans_up():
    idx = build_index()
    for r in refs():
        if r.name == "cpu":
            idx.remove(r)
    assert idx.names() == ["mem"]
    assert idx.label_values("host") == ["web-1", "web-2"]
    assert idx.label_values("dc") == ["eu"]
    for r in refs():
        idx.remove(r)
    assert len(idx) == 0 and idx.label_names() == []


# --- store --------------------------------------------------------------------------------------


def test_write_and_select():
    st = Store()
    fill(st, "cpu", {"host": "a"}, [1, 2, 3])
    got = st.select("cpu", [], T0, T0 + 100_000)
    assert len(got) == 1 and got[0].points == [(T0, 1.0), (T0 + 10_000, 2.0), (T0 + 20_000, 3.0)]
    assert got[0].ref.key == 'cpu{host="a"}'


def test_select_omits_series_without_points_in_range():
    st = Store()
    fill(st, "cpu", {"host": "a"}, [1, 2])
    assert st.select("cpu", [], T0 + 1_000_000, T0 + 2_000_000) == []


def test_label_order_does_not_create_a_new_series():
    st = Store()
    st.write("m", {"a": "1", "b": "2"}, T0, 1)
    st.write("m", {"b": "2", "a": "1"}, T0 + 1, 2)
    assert st.stats()["series"] == 1


def test_replace_and_out_of_order():
    st = Store(chunk_size=3)
    assert st.write("m", None, T0, 1) == "ok"
    assert st.write("m", None, T0, 5) == "replaced"
    for i in range(1, 5):
        st.write("m", None, T0 + i * 1000, i)
    with pytest.raises(OutOfOrder):
        st.write("m", None, T0 + 500, 1)
    assert st.write("m", None, T0 + 500, 1, strict=False) == "out_of_order"
    assert st.counters["rejected"] == 2
    assert st.counters["replaced"] == 1


def test_validation_errors_surface_from_write():
    st = Store()
    with pytest.raises(InvalidName):
        st.write("bad name", None, T0, 1)
    with pytest.raises(InvalidSample):
        st.write("m", None, -5, 1)
    assert st.stats()["series"] == 0


def test_write_many_skips_bad_samples():
    st = Store()
    res = st.write_many(
        [("m", {"a": "1"}, T0, 1), ("bad name", None, T0, 1), ("m", {"a": "1"}, T0, 2), ("m", {"a": "1"}, T0 + 1, float("inf")), ("m", {"a": "1"}, T0 + 1, 3)]
    )
    assert (res.accepted, res.replaced, res.rejected) == (2, 1, 2)
    assert "accepted=2" in repr(res)


def test_series_limit():
    st = Store(max_series=2)
    st.write("m", {"a": "1"}, T0, 1)
    st.write("m", {"a": "2"}, T0, 1)
    with pytest.raises(SeriesLimit):
        st.write("m", {"a": "3"}, T0, 1)
    st.write("m", {"a": "1"}, T0 + 1, 2)  # existing series are unaffected
    res = st.write_many([("m", {"a": "3"}, T0, 1)])
    assert res.rejected == 1


def test_instant_uses_the_lookback_window():
    st = Store()
    fill(st, "m", {"a": "1"}, [1, 2, 3])
    got = st.instant("m", [], T0 + 25_000, 10_000)
    assert [(r.key, p) for r, p in got] == [('m{a="1"}', (T0 + 20_000, 3.0))]
    assert st.instant("m", [], T0 + 100_000, 10_000) == []


def test_metadata_queries():
    st = Store()
    st.write("cpu", {"host": "a", "dc": "eu"}, T0, 1)
    st.write("mem", {"host": "b"}, T0 + 5, 1)
    assert st.metric_names() == ["cpu", "mem"]
    assert st.label_names() == ["dc", "host"]
    assert st.label_values("host") == ["a", "b"]
    assert st.last_timestamp() == T0 + 5
    assert Store().last_timestamp() is None
    assert len(st.series_refs("cpu")) == 1


def test_get_returns_the_series_or_none():
    st = Store()
    st.write("m", {"a": "1"}, T0, 1)
    assert st.get("m", {"a": "1"}) is not None
    assert st.get("m", {"a": "2"}) is None
    assert st.get("zzz") is None


def test_delete_series_with_matchers():
    st = Store()
    st.write("m", {"a": "1"}, T0, 1)
    st.write("m", {"a": "2"}, T0, 1)
    st.write("n", {"a": "1"}, T0, 1)
    assert st.delete_series("m", [Matcher("a", "=", "1")]) == 1
    assert st.stats()["series"] == 2
    assert st.label_values("a") == ["1", "2"]
    assert st.delete_series("m") == 1
    assert st.metric_names() == ["n"]
    # a deleted series can be written again from scratch
    st.write("m", {"a": "1"}, T0 - 10_000, 7)
    assert st.select("m", [], 0, 10 ** 15)[0].points == [(T0 - 10_000, 7.0)]


def test_retention_drops_old_points_and_empty_series():
    clock = Clock()
    st = Store(retention_ms=60_000, chunk_size=5, clock=clock)
    fill(st, "old", None, [1, 2, 3], start=T0 - 600_000)
    fill(st, "new", None, range(20), start=T0 - 100_000)
    points, series = st.enforce_retention()
    assert series == 1
    assert st.metric_names() == ["new"]
    got = st.select("new", [], 0, 10 ** 15)[0].points
    assert all(ts >= T0 - 60_000 for ts, _ in got)
    assert points >= 3


def test_retention_disabled_and_clock_required():
    assert Store().enforce_retention(T0) == (0, 0)
    from pulsedb.errors import NotFound

    with pytest.raises(NotFound):
        Store(retention_ms=1000).enforce_retention()
    assert Store(retention_ms=1000).enforce_retention(T0) == (0, 0)


def test_listeners_see_every_accepted_write_and_survive_errors():
    st = Store()
    seen = []
    st.subscribe(lambda ref, ts, v: seen.append((ref.key, ts, v)))
    st.subscribe(lambda ref, ts, v: 1 / 0)
    st.write("m", None, T0, 1)
    st.write("m", None, T0 + 1, 2)
    assert seen == [("m", T0, 1.0), ("m", T0 + 1, 2.0)]


def test_unsubscribe():
    st = Store()
    seen = []
    off = st.subscribe(lambda ref, ts, v: seen.append(ts))
    st.write("m", None, T0, 1)
    off()
    off()
    st.write("m", None, T0 + 1, 1)
    assert seen == [T0]


def test_stats_and_compression_ratio():
    st = Store(chunk_size=50)
    fill(st, "m", {"a": "1"}, [float(i % 3) for i in range(500)])
    s = st.stats()
    assert s["series"] == 1 and s["points"] == 500 and s["chunks"] == 10 and s["sealed_points"] == 500
    assert st.compression_ratio() > 4
    assert Store().compression_ratio() == 1.0


def test_concurrent_writers_do_not_lose_points():
    st = Store()

    def worker(n):
        for i in range(500):
            st.write("m", {"w": str(n)}, T0 + i, float(i))

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert st.stats()["points"] == 3000 and st.stats()["series"] == 6
