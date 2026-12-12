from __future__ import annotations

import math

import pytest

from pulsedb.errors import ParseError, QueryError
from pulsedb.query import Aggregate, Binary, Call, Engine, Neg, Number, Selector, lex, parse, result_to_json
from pulsedb.store import Store

from helpers import T0, fill

NOW = T0 + 590_000


@pytest.fixture
def eng():
    st = Store()
    for host, dc, base in (("a", "eu", 0.0), ("b", "eu", 0.5), ("c", "us", 1.0)):
        fill(st, "cpu", {"host": host, "dc": dc}, [base + (i % 10) / 10 for i in range(60)])
        fill(st, "reqs", {"host": host, "dc": dc}, [i * 5.0 for i in range(60)])
        fill(st, "mem_used", {"host": host}, [2.0] * 60)
        fill(st, "mem_total", {"host": host}, [8.0] * 60)
    return Engine(st)


def vec(result):
    return {tuple(s.labels): s.value for s in result}


def one(result):
    assert len(result) == 1, result
    return result[0].value


# --- lexer and parser ---------------------------------------------------------------------------


def test_lexer_tokens():
    kinds = [(t.kind, t.text) for t in lex('sum(rate(a_b{x=~"y"}[5m])) by (z) >= 1.5e3')]
    assert ("ident", "sum") in kinds and ("op", "=~") in kinds and ("op", ">=") in kinds
    assert ("number", "1.5e3") in kinds and ("string", "y") in kinds
    assert kinds[-1][0] == "eof"


def test_lexer_strings_and_escapes():
    toks = lex('"a\\"b" \'c\' "tab\\there"')
    assert [t.text for t in toks[:3]] == ['a"b', "c", "tab\there"]


def test_lexer_comments_and_whitespace():
    assert [t.kind for t in lex("  1 # nothing here\n + 2")] == ["number", "op", "number", "eof"]


@pytest.mark.parametrize("text", ['"unterminated', "a @ b", "1 $ 2"])
def test_lexer_errors(text):
    with pytest.raises(ParseError):
        lex(text)


def test_parse_selector_forms():
    s = parse('cpu{host="a",dc!="us"}')
    assert isinstance(s, Selector) and s.name == "cpu" and len(s.matchers) == 2
    assert parse("cpu").matchers == []
    s = parse('{__name__=~"c.*"}')
    assert s.name is None and s.matchers[0].label == "__name__"
    s = parse("cpu[5m] offset 1h") if False else parse("avg_over_time(cpu[5m] offset 1h)").args[0]
    assert s.range_ms == 300_000 and s.offset_ms == 3_600_000


def test_parse_dotted_and_colon_names():
    assert parse("http.requests:rate").name == "http.requests:rate"


def test_parse_precedence_and_associativity():
    assert repr(parse("1 + 2 * 3")) == "(1.0 + (2.0 * 3.0))"
    assert repr(parse("(1 + 2) * 3")) == "((1.0 + 2.0) * 3.0)"
    assert repr(parse("2 ^ 3 ^ 2")) == "(2.0 ^ (3.0 ^ 2.0))"
    assert repr(parse("10 - 4 - 3")) == "((10.0 - 4.0) - 3.0)"
    assert repr(parse("1 + 2 > 2")) == "((1.0 + 2.0) > 2.0)"


def test_parse_unary_minus():
    assert isinstance(parse("-5"), Number) and parse("-5").value == -5
    assert isinstance(parse("-cpu"), Neg)
    assert parse("--5").value == 5
    assert parse("+3").value == 3


def test_parse_aggregate_both_grouping_positions():
    a = parse("sum by (host, dc) (cpu)")
    b = parse("sum(cpu) by (host, dc)")
    assert isinstance(a, Aggregate) and a.grouping == ("host", "dc") == b.grouping
    c = parse("avg without (host) (cpu)")
    assert c.without and c.grouping == ("host",)
    assert parse("count(cpu)").grouping == ()


def test_parse_parameterised_aggregators():
    t = parse("topk(3, cpu)")
    assert isinstance(t, Aggregate) and t.param.value == 3
    q = parse("quantile(0.9, cpu) by (dc)")
    assert q.param.value == 0.9 and q.grouping == ("dc",)


def test_parse_calls():
    c = parse("rate(reqs[1m])")
    assert isinstance(c, Call) and c.func == "rate"
    assert isinstance(parse("clamp(cpu, 0, 1)"), Call)
    assert isinstance(parse("time()"), Call)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "cpu +",
        "cpu{host=}",
        "cpu{host}",
        'cpu{host="a"',
        "cpu{}[",
        "(cpu",
        "rate(cpu)",  # needs a range
        "rate(cpu[5m], 1)",
        "nosuchfunc(cpu)",
        "topk(cpu)",
        "sum(cpu, cpu)",
        "sum(",
        "{}",
        'cpu{host=~"("}',
        "cpu cpu",
        "1 2",
        "avg_over_time(cpu[5x])",
        "abs()",
    ],
)
def test_parse_errors(text):
    with pytest.raises(ParseError):
        parse(text)


def test_parse_error_carries_position():
    with pytest.raises(ParseError) as ei:
        parse("cpu + * 2")
    assert ei.value.pos == 6


# --- selectors and instants ---------------------------------------------------------------------


def test_instant_selector_returns_latest_values(eng):
    got = eng.instant("cpu", NOW)
    assert len(got) == 3
    assert vec(got)[(("__name__", "cpu"), ("dc", "eu"), ("host", "a"))] == pytest.approx(0.9)


def test_matchers_filter(eng):
    assert len(eng.instant('cpu{dc="eu"}', NOW)) == 2
    assert len(eng.instant('cpu{host=~"a|c"}', NOW)) == 2
    assert len(eng.instant('cpu{host!~"a|c"}', NOW)) == 1
    assert eng.instant('cpu{dc="nope"}', NOW) == []


def test_name_matcher_without_a_metric_name(eng):
    assert len(eng.instant('{__name__=~"mem_.*"}', NOW)) == 6


def test_stale_series_are_not_returned(eng):
    assert eng.instant("cpu", NOW + 3_600_000) == []


def test_offset_looks_back(eng):
    now = vec(eng.instant("cpu{host=\"a\"}", NOW))
    past = vec(eng.instant('cpu{host="a"} offset 1m', NOW))
    assert list(now.values()) == [pytest.approx(0.9)]
    assert list(past.values()) == [pytest.approx(0.3)]


def test_bare_range_selector_is_an_error(eng):
    with pytest.raises(QueryError):
        eng.instant("cpu[5m]", NOW)  # a range selector is only valid inside a function


# --- functions ----------------------------------------------------------------------------------


def test_rate_over_a_counter(eng):
    got = eng.instant("rate(reqs[1m])", NOW)
    assert len(got) == 3
    assert all(s.value == pytest.approx(0.5) for s in got)
    assert all(s.get("__name__") is None for s in got)


def test_over_time_functions(eng):
    assert vec(eng.instant('max_over_time(cpu{host="a"}[1m])', NOW)).popitem()[1] == pytest.approx(0.9)
    assert vec(eng.instant('min_over_time(cpu{host="a"}[1m])', NOW)).popitem()[1] == pytest.approx(0.4)
    assert vec(eng.instant('count_over_time(cpu{host="a"}[1m])', NOW)).popitem()[1] == 6
    assert vec(eng.instant('avg_over_time(cpu{host="a"}[1m])', NOW)).popitem()[1] == pytest.approx(0.65)


def test_window_is_open_on_the_left_closed_on_the_right(eng):
    # points at NOW-60s .. NOW; a [60s] window holds the last six, not seven
    assert one(eng.instant('count_over_time(cpu{host="a"}[60s])', NOW)) == 6


def test_quantile_over_time_and_predict_linear(eng):
    assert one(eng.instant('quantile_over_time(0.5, cpu{host="a"}[5m])', NOW)) == pytest.approx(0.45)
    assert one(eng.instant('predict_linear(reqs{host="a"}[1m], 60)', NOW)) == pytest.approx(295 + 60 * 0.5)


def test_series_with_no_points_in_window_are_dropped(eng):
    assert eng.instant("rate(reqs[1m])", NOW + 3_600_000) == []


def test_math_functions_on_vectors_and_scalars(eng):
    assert one(eng.instant('abs(-cpu{host="a"})', NOW)) == pytest.approx(0.9)
    assert eng.instant("sqrt(16)", NOW) == 4.0
    assert one(eng.instant('floor(cpu{host="a"} * 10)', NOW)) == 9
    assert one(eng.instant('clamp(cpu{host="c"}, 0, 1.5)', NOW)) == pytest.approx(1.5)
    assert one(eng.instant('clamp_min(cpu{host="a"}, 2)', NOW)) == 2
    assert one(eng.instant('clamp_max(cpu{host="c"}, 1)', NOW)) == 1
    assert eng.instant("sqrt(-1)", NOW) != eng.instant("sqrt(-1)", NOW)  # nan


def test_nan_results_are_dropped_from_vectors(eng):
    assert eng.instant("ln(cpu{host=\"a\"} - 5)", NOW) == []


def test_time_function(eng):
    assert eng.instant("time()", NOW) == NOW / 1000.0


def test_absent(eng):
    assert eng.instant("absent(cpu)", NOW) == []
    got = eng.instant('absent(nothing{job="x"})', NOW)
    assert len(got) == 1 and got[0].value == 1 and got[0].get("job") == "x"


def test_scalar_and_vector_conversion(eng):
    assert eng.instant('scalar(cpu{host="a"})', NOW) == pytest.approx(0.9)
    assert math.isnan(eng.instant("scalar(cpu)", NOW))
    got = eng.instant("vector(3)", NOW)
    assert got[0].labels == () and got[0].value == 3


# --- aggregation --------------------------------------------------------------------------------


def test_sum_and_count_without_grouping(eng):
    assert one(eng.instant("sum(cpu)", NOW)) == pytest.approx(0.9 + 1.4 + 1.9)
    assert one(eng.instant("count(cpu)", NOW)) == 3
    assert one(eng.instant("avg(cpu)", NOW)) == pytest.approx(1.4)
    assert one(eng.instant("min(cpu)", NOW)) == pytest.approx(0.9)
    assert one(eng.instant("max(cpu)", NOW)) == pytest.approx(1.9)


def test_group_by_labels(eng):
    got = vec(eng.instant("sum(cpu) by (dc)", NOW))
    assert got[(("dc", "eu"),)] == pytest.approx(2.3)
    assert got[(("dc", "us"),)] == pytest.approx(1.9)


def test_group_without_labels(eng):
    got = vec(eng.instant("sum without (host) (cpu)", NOW))
    assert set(got) == {(("dc", "eu"),), (("dc", "us"),)}


def test_grouping_by_a_missing_label_collapses_to_one_group(eng):
    assert len(eng.instant("sum(cpu) by (nothing)", NOW)) == 1


def test_topk_and_bottomk(eng):
    top = eng.instant("topk(2, cpu)", NOW)
    assert sorted(s.get("host") for s in top) == ["b", "c"]
    bottom = eng.instant("bottomk(1, cpu)", NOW)
    assert [s.get("host") for s in bottom] == ["a"]
    assert len(eng.instant("topk(10, cpu)", NOW)) == 3
    assert eng.instant("topk(0, cpu)", NOW) == []


def test_topk_per_group(eng):
    got = eng.instant("topk(1, cpu) by (dc)", NOW)
    assert sorted(s.get("host") for s in got) == ["b", "c"]


def test_quantile_aggregator(eng):
    assert one(eng.instant("quantile(0.5, cpu)", NOW)) == pytest.approx(1.4)


def test_stddev_aggregator(eng):
    assert one(eng.instant("stddev(cpu)", NOW)) == pytest.approx(math.sqrt(((0.5) ** 2 * 2) / 3))


def test_aggregating_a_scalar_is_an_error(eng):
    with pytest.raises(QueryError):
        eng.instant("sum(5)", NOW)


def test_aggregation_of_aggregation(eng):
    assert one(eng.instant("max(sum(cpu) by (dc))", NOW)) == pytest.approx(2.3)


def test_nested_rate_into_sum(eng):
    got = vec(eng.instant("sum(rate(reqs[1m])) by (dc)", NOW))
    assert got[(("dc", "eu"),)] == pytest.approx(1.0)
    assert got[(("dc", "us"),)] == pytest.approx(0.5)


# --- binary operators ---------------------------------------------------------------------------


def test_scalar_arithmetic(eng):
    assert eng.instant("1 + 2 * 3", NOW) == 7
    assert eng.instant("2 ^ 3 ^ 2", NOW) == 512
    assert eng.instant("10 % 4", NOW) == 2
    assert eng.instant("(1 + 2) * (3 + 4)", NOW) == 21
    assert eng.instant("1 > 2", NOW) == 0.0
    assert eng.instant("2 > 1", NOW) == 1.0
    assert math.isnan(eng.instant("1 / 0", NOW))


def test_vector_scalar_arithmetic_drops_the_name(eng):
    got = eng.instant('cpu{host="a"} * 100', NOW)
    assert got[0].value == pytest.approx(90) and got[0].get("__name__") is None
    assert one(eng.instant('100 - cpu{host="a"} * 100', NOW)) == pytest.approx(10)


def test_vector_vector_arithmetic_matches_on_labels(eng):
    got = eng.instant("mem_used / mem_total * 100", NOW)
    assert len(got) == 3 and all(s.value == pytest.approx(25) for s in got)
    assert sorted(s.get("host") for s in got) == ["a", "b", "c"]


def test_vector_vector_unmatched_series_are_dropped(eng):
    got = eng.instant('mem_used + mem_total{host="a"}', NOW)
    assert len(got) == 1 and got[0].get("host") == "a"


def test_comparison_filters_and_keeps_values(eng):
    got = eng.instant("cpu > 1", NOW)
    assert sorted(s.get("host") for s in got) == ["b", "c"]
    assert sorted(s.value for s in got) == pytest.approx([1.4, 1.9])
    assert eng.instant("cpu > 100", NOW) == []
    assert len(eng.instant("cpu != 0", NOW)) == 3


def test_scalar_on_the_left_of_a_comparison(eng):
    assert len(eng.instant("1 < cpu", NOW)) == 2


def test_vector_to_vector_comparison(eng):
    got = eng.instant("cpu > cpu offset 1m", NOW)  # latest 0.9 vs 0.3 one minute ago: all three rise
    assert len(got) == 3
    assert eng.instant("cpu < cpu offset 1m", NOW) == []


def test_alert_style_expression(eng):
    got = eng.instant("avg_over_time(cpu[5m]) > 0.9", NOW)
    assert sorted(s.get("host") for s in got) == ["b", "c"]


def test_ratio_of_aggregates(eng):
    assert one(eng.instant("sum(mem_used) / sum(mem_total)", NOW)) == pytest.approx(0.25)


def test_negating_a_vector(eng):
    assert one(eng.instant('-cpu{host="a"}', NOW)) == pytest.approx(-0.9)


def test_a_range_selector_inside_arithmetic_is_rejected(eng):
    with pytest.raises(QueryError):
        eng.instant("cpu[5m] + 1", NOW)


# --- range queries ------------------------------------------------------------------------------


def test_range_query_returns_one_series_per_label_set(eng):
    out = eng.range("cpu", T0 + 100_000, T0 + 200_000, 10_000)
    assert len(out) == 3
    assert all(len(s.points) == 11 for s in out)
    assert out[0].points[0][0] == T0 + 100_000


def test_range_query_matches_repeated_instant_queries(eng):
    q = "sum(rate(reqs[1m])) by (dc)"
    rng = eng.range(q, T0 + 120_000, T0 + 300_000, 15_000)
    for series in rng:
        for ts, v in series.points:
            inst = vec(eng.instant(q, ts))
            assert inst[series.labels] == pytest.approx(v)


def test_range_query_with_windows_and_offsets_matches_instant(eng):
    q = 'max_over_time(cpu[2m] offset 30s) > 0.5'
    rng = eng.range(q, T0 + 200_000, T0 + 500_000, 20_000)
    assert rng
    for series in rng:
        for ts, v in series.points:
            assert vec(eng.instant(q, ts))[series.labels] == pytest.approx(v)


def test_range_query_omits_steps_with_no_data(eng):
    out = eng.range("cpu > 1.5", T0, NOW, 10_000)
    assert len(out) == 1 and out[0].labels  # only host c ever exceeds 1.5
    assert 0 < len(out[0].points) < 60


def test_range_query_over_a_scalar(eng):
    out = eng.range("1 + 1", T0, T0 + 30_000, 10_000)
    assert len(out) == 1 and out[0].points == [(T0 + i * 10_000, 2.0) for i in range(4)]


def test_range_query_validation(eng):
    with pytest.raises(QueryError):
        eng.range("cpu", T0, T0 + 1000, 0)
    with pytest.raises(QueryError):
        eng.range("cpu", T0 + 1000, T0, 10)
    with pytest.raises(QueryError):
        eng.range("cpu", 0, 10 ** 12, 1)


def test_range_series_serialises(eng):
    d = eng.range("cpu", T0, T0 + 10_000, 10_000)[0].as_dict()
    assert d["labels"]["host"] == "a" and d["points"][0][0] == T0


def test_lookback_is_configurable():
    st = Store()
    fill(st, "m", None, [1.0])
    assert len(Engine(st, lookback_ms=60_000).instant("m", T0 + 30_000)) == 1
    assert Engine(st, lookback_ms=60_000).instant("m", T0 + 90_000) == []
    assert len(Engine(st, lookback_ms=600_000).instant("m", T0 + 90_000)) == 1


def test_result_to_json(eng):
    assert result_to_json(3.0) == {"type": "scalar", "value": 3.0}
    j = result_to_json(eng.instant("sum(cpu) by (dc)", NOW))
    assert j["type"] == "vector" and {s["labels"]["dc"] for s in j["samples"]} == {"eu", "us"}


def test_results_are_sorted_for_stable_output(eng):
    got = eng.instant("cpu", NOW)
    assert [s.labels for s in got] == sorted(s.labels for s in got)


def test_precompiled_ast_can_be_reused(eng):
    ast = parse("sum(cpu)")
    assert eng.instant(ast, NOW)[0].value == eng.instant("sum(cpu)", NOW)[0].value
