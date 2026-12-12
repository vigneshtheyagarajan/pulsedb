"""End-to-end stories that use the service the way an operator would."""
from __future__ import annotations

import pytest

from pulsedb.alerts import Rule
from pulsedb.index import Matcher
from pulsedb.rollup import RollupRule
from pulsedb.server import Api
from pulsedb.service import Service

from helpers import T0, Clock


def feed(svc, host, start, values, step=10_000, name="cpu"):
    lines = "\n".join(f"{name},host={host} value={v} {start + i * step}" for i, v in enumerate(values))
    return svc.write_lines(lines)


def test_incident_timeline_pending_firing_resolved():
    clock = Clock(T0)
    svc = Service(clock=clock, lookback_ms=30_000)
    svc.alerts.add_rule(Rule("HighCpu", "avg_over_time(cpu[1m]) > 0.8", for_ms=60_000, labels={"sev": "page"}))
    timeline = []
    values = [0.2] * 6 + [0.95] * 30 + [0.1] * 30
    for i, v in enumerate(values):
        clock.now = T0 + i * 10_000
        feed(svc, "web-1", clock.now, [v])
        for n in svc.tick():
            timeline.append((i, n.kind))
    kinds = [k for _, k in timeline]
    assert kinds == ["firing", "resolved"]
    fire_at, resolve_at = timeline[0][0], timeline[1][0]
    assert fire_at >= 6 + 6  # needs the average to cross, then 60s of 'for'
    assert resolve_at > 36


def test_silencing_a_noisy_host_during_maintenance():
    clock = Clock(T0)
    svc = Service(clock=clock)
    svc.alerts.add_rule(Rule("Down", "up == 0"))
    api = Api(svc)
    api.handle("POST", "/silences", b'{"matchers":[{"label":"host","op":"=","value":"db-1"}],"duration_ms":300000}')
    for host in ("db-1", "db-2"):
        feed(svc, host, T0, [0], name="up")
    sent = svc.tick(T0)
    assert [n.alert["labels"]["host"] for n in sent] == ["db-2"]
    clock.now = T0 + 301_000
    feed(svc, "db-1", clock.now, [0], name="up")
    feed(svc, "db-2", clock.now, [0], name="up")
    assert [n.alert["labels"]["host"] for n in svc.tick()] == ["db-1"]


def test_dashboard_queries_over_a_busy_fleet():
    svc = Service(clock=Clock(T0 + 1_800_000))
    for h in range(20):
        feed(svc, f"web-{h:02d}", T0, [h * 10 + (i % 7) for i in range(180)], name="reqs")
        feed(svc, f"web-{h:02d}", T0, [h / 20] * 180)
    eng = svc.engine
    end = T0 + 1_790_000
    top = eng.instant("topk(3, avg_over_time(cpu[10m]))", end)
    assert [s.get("host") for s in top] == ["web-17", "web-18", "web-19"] or sorted(s.get("host") for s in top) == ["web-17", "web-18", "web-19"]
    hot = eng.instant("count(cpu > 0.5)", end)
    assert hot[0].value == 9
    series = eng.range("avg(cpu)", T0, end, 60_000)
    assert len(series) == 1 and len(series[0].points) == 30
    assert all(v == pytest.approx(0.475) for _, v in series[0].points)


def test_rollups_let_long_range_queries_use_far_fewer_points():
    clock = Clock(T0 + 7_200_000)
    svc = Service(clock=clock)
    feed(svc, "a", T0, [float(i % 60) for i in range(720)])
    svc.rollups.append(RollupRule("cpu", 300_000, "avg", target="cpu_5m"))
    svc.tick()
    raw = svc.store.select("cpu", [], 0, 10 ** 15)[0].points
    rolled = svc.store.select("cpu_5m", [], 0, 10 ** 15)[0].points
    assert len(raw) == 720 and len(rolled) == 24
    overall_raw = sum(v for _, v in raw) / len(raw)
    overall_rolled = sum(v for _, v in rolled) / len(rolled)
    assert overall_rolled == pytest.approx(overall_raw, rel=0.05)


def test_retention_keeps_the_dashboard_window_only():
    clock = Clock(T0 + 3_600_000)
    svc = Service(clock=clock, retention_ms=1_800_000)
    feed(svc, "a", T0, list(range(360)))
    svc.tick()
    pts = svc.store.select("cpu", [], 0, 10 ** 15)[0].points
    assert pts[0][0] >= clock.now - 1_800_000
    assert pts[-1][0] == T0 + 3_590_000
    feed(svc, "gone", T0, [1, 2, 3])
    svc.tick()
    assert svc.store.label_values("host") == ["a"]


def test_a_service_can_be_killed_and_restarted_without_losing_alert_inputs(tmp_path):
    clock = Clock(T0)
    svc = Service(clock=clock, data_dir=str(tmp_path))
    feed(svc, "a", T0, [1, 2, 3, 4, 5])
    svc.durable.sync()
    # no close(): the process "crashes"
    svc2 = Service(clock=clock, data_dir=str(tmp_path))
    assert svc2.engine.instant("max_over_time(cpu[5m])", T0 + 40_000)[0].value == 5
    svc2.close()
    svc.close()


def test_cardinality_guard_protects_the_server():
    svc = Service(clock=Clock(T0), max_series=50)
    res, errors = svc.write_lines("\n".join(f"req,id={i} value=1 {T0}" for i in range(200)))
    assert res.accepted == 50 and res.rejected == 150
    assert svc.store.stats()["series"] == 50
    # existing series keep working
    res, _ = svc.write_lines(f"req,id=3 value=2 {T0 + 1000}")
    assert res.accepted == 1


def test_late_data_inside_the_head_chunk_is_accepted_but_not_before_sealed_data():
    svc = Service(clock=Clock(T0))
    feed(svc, "a", T0 + 100_000, [1, 2, 3])
    res, _ = svc.write_lines(f"cpu,host=a value=9 {T0 + 105_000}")
    assert res.accepted == 1
    pts = svc.store.select("cpu", [Matcher("host", "=", "a")], 0, 10 ** 15)[0].points
    assert [t for t, _ in pts] == sorted(t for t, _ in pts) and len(pts) == 4


def test_unicode_label_values_work_through_the_whole_stack():
    svc = Service(clock=Clock(T0))
    svc.write_lines(f"temp,city=Zürich value=3 {T0}")
    got = svc.engine.instant('temp{city="Zürich"}', T0)
    assert got[0].value == 3 and got[0].get("city") == "Zürich"
