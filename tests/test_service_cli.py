from __future__ import annotations

import pytest

from pulsedb.alerts import Rule
from pulsedb.cli import main
from pulsedb.errors import PulseError
from pulsedb.rollup import RollupRule
from pulsedb.service import Service
from pulsedb.simulator import Simulator

from helpers import T0, Clock


def test_tick_runs_rollups_alerts_and_retention():
    clock = Clock(T0 + 600_000)
    svc = Service(clock=clock, retention_ms=300_000)
    svc.write_lines("\n".join(f"cpu,host=a value=0.99 {T0 + i * 10_000}" for i in range(60)))
    svc.alerts.add_rule(Rule("Hot", "cpu > 0.9"))
    svc.rollups.append(RollupRule("cpu", 60_000, "avg"))
    notes = svc.tick()
    assert [n.kind for n in notes] == ["firing"]
    assert "cpu:60s:avg" in svc.store.metric_names()
    pts = svc.store.select("cpu", [], 0, 10 ** 15)[0].points
    assert min(t for t, _ in pts) >= clock.now - 300_000


def test_tick_takes_periodic_snapshots(tmp_path):
    clock = Clock()
    svc = Service(clock=clock, data_dir=str(tmp_path), snapshot_every_ms=60_000)
    svc.write_lines(f"m value=1 {clock.now}")
    svc.tick()
    assert svc.durable.snapshot_n == 0
    clock.advance(60_000)
    svc.tick()
    assert svc.durable.snapshot_n == 1
    svc.close()


def test_parse_time_and_step():
    svc = Service(clock=Clock(1_000_000))
    assert svc.parse_time(None) == 1_000_000
    assert svc.parse_time("") == 1_000_000
    assert svc.parse_time("5000") == 5000
    assert svc.parse_time("-30s") == 970_000
    assert svc.parse_time("now") == 1_000_000
    assert svc.parse_time(None, default=7) == 7
    assert svc.parse_step("15s") == 15_000 and svc.parse_step("500") == 500
    with pytest.raises(PulseError):
        svc.parse_time("tomorrow")


def test_status_counts():
    svc = Service(clock=Clock())
    svc.write_lines("m value=1 1\nbad")
    st = svc.status()
    assert st["ingested_lines"] == 1 and st["ingest_errors"] == 1 and st["series"] == 1


# --- simulator ----------------------------------------------------------------------------------


def test_simulator_is_deterministic():
    a = list(Simulator(3, seed=5).run(20))
    b = list(Simulator(3, seed=5).run(20))
    c = list(Simulator(3, seed=6).run(20))
    assert a == b and a != c


def test_simulator_shape():
    sim = Simulator(4, seed=1, interval_ms=5000)
    first = sim.tick()
    assert len(first) == 16
    assert {s[0] for s in first} == {"cpu_usage", "memory_used_gb", "requests_total", "latency_ms"}
    assert {s[1]["dc"] for s in first} == {"eu", "us"}
    t0 = first[0][2]
    assert sim.tick()[0][2] == t0 + 5000


def test_simulated_counters_never_decrease_and_cpu_is_bounded():
    reqs = {}
    for name, labels, ts, v in Simulator(3, seed=2).run(300):
        if name == "cpu_usage":
            assert 0 <= v <= 1
        if name == "requests_total":
            h = labels["host"]
            assert v >= reqs.get(h, 0)
            reqs[h] = v


def test_simulated_data_loads_and_queries():
    sim = Simulator(5, seed=3)
    svc = Service(clock=lambda: sim.ts)
    for name, labels, ts, v in sim.run(200):
        svc.store.write(name, labels, ts, v, strict=False)
    assert svc.status()["series"] == 20
    assert svc.engine.instant("count(cpu_usage)", sim.ts)[0].value == 5
    assert svc.engine.instant("sum(rate(requests_total[5m]))", sim.ts)[0].value > 0
    assert svc.store.compression_ratio() > 1.5


# --- cli ----------------------------------------------------------------------------------------


def test_cli_simulate_prints_results(capsys):
    assert main(["simulate", "--hosts", "3", "--ticks", "60", "--query", "count(cpu_usage)"]) == 0
    out = capsys.readouterr().out
    assert "wrote 720 samples" in out and "count(cpu_usage) =>" in out


def test_cli_simulate_persists_and_query_reads_it_back(tmp_path, capsys):
    assert main(["simulate", "--hosts", "2", "--ticks", "30", "--data", str(tmp_path)]) == 0
    capsys.readouterr()
    assert main(["query", "--data", str(tmp_path), "count(cpu_usage)"]) == 0
    assert capsys.readouterr().out.strip().endswith("2")


def test_cli_query_reports_errors(tmp_path, capsys):
    assert main(["query", "--data", str(tmp_path), "cpu +"]) == 2
    assert "error" in capsys.readouterr().err


def test_cli_query_scalar(tmp_path, capsys):
    assert main(["query", "--data", str(tmp_path), "1 + 2"]) == 0
    assert capsys.readouterr().out.strip() == "3.0"


def test_cli_bench(capsys):
    assert main(["bench", "--hosts", "2", "--ticks", "30"]) == 0
    out = capsys.readouterr().out
    assert "writes/s" in out and "compression" in out


def test_cli_requires_a_subcommand():
    with pytest.raises(SystemExit):
        main([])
