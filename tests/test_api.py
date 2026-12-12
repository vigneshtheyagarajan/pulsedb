from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from pulsedb.server import Api, PulseServer
from pulsedb.service import Service

from helpers import T0, Clock


@pytest.fixture
def clock():
    return Clock(T0 + 600_000)


@pytest.fixture
def svc(clock):
    return Service(clock=clock)


@pytest.fixture
def api(svc):
    return Api(svc)


def call(api, method, url, body=None, headers=None):
    data = json.dumps(body).encode() if isinstance(body, (dict, list)) else (body or b"")
    if isinstance(data, str):
        data = data.encode()
    res = api.handle(method, url, data, headers)
    return res.status, res.body


def load(api, hosts=("a", "b"), n=60):
    lines = []
    for h in hosts:
        for i in range(n):
            lines.append(f"cpu,host={h} value={0.1 * (i % 10)} {T0 + i * 10_000}")
            lines.append(f"reqs,host={h} value={i * 5} {T0 + i * 10_000}")
    return call(api, "POST", "/write", "\n".join(lines))


def test_healthz(api):
    assert call(api, "GET", "/healthz") == (200, {"status": "ok"})


def test_write_then_query(api):
    st, body = load(api)
    assert st == 200 and body["accepted"] == 240 and body["error_count"] == 0
    st, body = call(api, "GET", "/query?query=sum(cpu)&time=" + str(T0 + 590_000))
    assert st == 200 and body["data"]["type"] == "vector"
    assert body["data"]["samples"][0]["value"] == pytest.approx(1.8)


def test_write_reports_bad_lines_but_keeps_good_ones(api):
    st, body = call(api, "POST", "/write", f"m value=1 {T0}\nbroken line\nm value=2 {T0 + 1}")
    assert st == 200 and body["accepted"] == 2 and body["error_count"] == 1
    assert body["errors"][0] == {"line": 2, "error": body["errors"][0]["error"]}


def test_write_of_only_bad_lines_is_a_400(api):
    st, body = call(api, "POST", "/write", "nonsense")
    assert st == 400 and body["error_count"] == 1


def test_write_without_a_timestamp_uses_the_server_clock(api, svc, clock):
    call(api, "POST", "/write", "m value=3")
    assert svc.store.select("m", [], 0, 10 ** 15)[0].points == [(clock.now, 3.0)]


def test_write_precision(api, svc):
    call(api, "POST", "/write?precision=s", "m value=1 1700000000")
    assert svc.store.select("m", [], 0, 10 ** 15)[0].points[0][0] == 1_700_000_000_000
    st, _ = call(api, "POST", "/write?precision=h", "m value=1 1")
    assert st == 400


def test_instant_query_defaults_to_now(api, svc):
    call(api, "POST", "/write", f"m value=7 {svc.clock()}")
    st, body = call(api, "GET", "/query?query=m")
    assert st == 200 and body["data"]["samples"][0]["value"] == 7


def test_scalar_query(api):
    st, body = call(api, "GET", "/query?query=1%2B2")
    assert body["data"] == {"type": "scalar", "value": 3.0}


def test_relative_times(api, svc):
    call(api, "POST", "/write", f"m value=7 {svc.clock() - 120_000}")
    st, body = call(api, "GET", "/query?query=m&time=-1m")
    assert st == 200 and body["data"]["samples"][0]["value"] == 7
    assert call(api, "GET", "/query?query=m&time=now")[0] == 200
    assert call(api, "GET", "/query?query=m&time=yesterday")[0] == 400


def test_query_errors_are_clean_400s(api):
    st, body = call(api, "GET", "/query?query=cpu%20%2B")
    assert st == 400 and body["error"]["code"] == "parse_error"
    assert call(api, "GET", "/query")[0] == 400
    assert call(api, "GET", "/query?query=sum(5)")[0] == 400


def test_range_query(api):
    load(api)
    st, body = call(api, "GET", f"/query_range?query=cpu&start={T0}&end={T0 + 100_000}&step=10s")
    assert st == 200 and len(body["data"]) == 2 and len(body["data"][0]["points"]) == 11
    assert body["step"] == 10_000


def test_range_query_defaults_and_validation(api):
    load(api)
    assert call(api, "GET", "/query_range?query=cpu&step=60s")[0] == 200
    assert call(api, "GET", f"/query_range?query=cpu&start={T0}&end={T0 + 10}&step=0")[0] == 400
    assert call(api, "GET", f"/query_range?query=cpu&start={T0 + 10}&end={T0}&step=1s")[0] == 400
    assert call(api, "GET", f"/query_range?query=cpu&start={T0}&end={T0 + 10 ** 10}&step=1")[0] == 400
    assert call(api, "GET", "/query_range?query=cpu&step=junk")[0] == 400


def test_series_listing(api):
    load(api)
    st, body = call(api, "GET", "/series")
    assert body["total"] == 4
    st, body = call(api, "GET", "/series?match=" + 'cpu{host="a"}'.replace('"', "%22"))
    assert body["total"] == 1 and body["series"][0]["host"] == "a"
    assert call(api, "GET", "/series?limit=1")[1]["series"].__len__() == 1
    assert call(api, "GET", "/series?match=cpu[5m]")[0] == 400


def test_metadata_endpoints(api):
    load(api)
    assert call(api, "GET", "/metrics")[1] == {"metrics": ["cpu", "reqs"]}
    assert "host" in call(api, "GET", "/labels")[1]["labels"]
    assert call(api, "GET", "/label/host/values")[1]["values"] == ["a", "b"]
    assert call(api, "GET", "/label/nothing/values")[1]["values"] == []


def test_status(api):
    load(api)
    st, body = call(api, "GET", "/status")
    assert body["series"] == 4 and body["points"] == 240 and body["ingested_lines"] == 240


def test_unknown_route_and_wrong_method(api):
    assert call(api, "GET", "/nope")[0] == 404
    st, body = call(api, "GET", "/write")
    assert st == 405 and body["error"]["code"] == "method_not_allowed"
    assert call(api, "POST", "/query?query=1")[0] == 405


def test_token_protects_everything_but_healthz(svc):
    api = Api(svc, token="s3cret")
    assert call(api, "GET", "/healthz")[0] == 200
    assert call(api, "GET", "/status")[0] == 401
    assert call(api, "GET", "/status", headers={"Authorization": "Bearer wrong"})[0] == 401
    assert call(api, "GET", "/status", headers={"authorization": "Bearer s3cret"})[0] == 200


def test_rule_lifecycle_and_alerts(api, svc, clock):
    load(api, hosts=("a",))
    st, body = call(api, "POST", "/rules", {"name": "Hot", "expr": "cpu > 0.5", "for": "0s", "labels": {"sev": "page"}})
    assert st == 201
    assert call(api, "GET", "/rules")[1]["rules"][0]["name"] == "Hot"
    clock.now = T0 + 590_000
    notes = svc.tick()
    assert len(notes) == 1
    st, body = call(api, "GET", "/alerts")
    assert body["alerts"][0]["state"] == "firing" and body["alerts"][0]["labels"]["sev"] == "page"
    assert body["history"][0]["kind"] == "firing"
    assert call(api, "DELETE", "/rules/Hot")[0] == 200
    assert call(api, "DELETE", "/rules/Hot")[0] == 404
    assert call(api, "GET", "/alerts")[1]["alerts"] == []


def test_rule_validation_errors(api):
    assert call(api, "POST", "/rules", {"name": "x"})[0] == 400
    assert call(api, "POST", "/rules", {"name": "x", "expr": "cpu >"})[0] == 400
    assert call(api, "POST", "/rules", b"not json")[0] == 400
    assert call(api, "POST", "/rules", [1, 2])[0] == 400


def test_silence_lifecycle(api, svc, clock):
    st, body = call(api, "POST", "/silences", {"matchers": [{"label": "host", "op": "=", "value": "a"}], "duration_ms": 60_000, "comment": "maintenance"})
    assert st == 201 and body["id"] == 1 and body["ends"] == clock.now + 60_000
    assert len(call(api, "GET", "/silences")[1]["silences"]) == 1
    assert call(api, "DELETE", "/silences/1")[0] == 200
    assert call(api, "DELETE", "/silences/1")[0] == 404
    assert call(api, "DELETE", "/silences/x")[0] == 404
    assert call(api, "POST", "/silences", {"matchers": []})[0] == 400
    assert call(api, "POST", "/silences", {"matchers": ["bad"]})[0] == 400
    assert call(api, "POST", "/silences", {"matchers": [{"label": "a", "op": "~", "value": "b"}]})[0] == 400


def test_snapshot_needs_a_data_directory(api):
    assert call(api, "POST", "/snapshot")[0] == 400


def test_snapshot_with_a_data_directory(tmp_path, clock):
    svc = Service(clock=clock, data_dir=str(tmp_path))
    api = Api(svc)
    load(api, hosts=("a",), n=5)
    st, body = call(api, "POST", "/snapshot")
    assert st == 200 and body["points"] == 10
    svc.close()
    svc2 = Service(clock=clock, data_dir=str(tmp_path))
    assert svc2.store.stats()["points"] == 10
    svc2.close()


def test_internal_errors_do_not_leak_details(api, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret path /etc/shadow")

    monkeypatch.setattr(api.svc.engine, "instant", boom)
    st, body = call(api, "GET", "/query?query=1")
    assert st == 500 and "shadow" not in json.dumps(body)


# --- real sockets -------------------------------------------------------------------------------


def http(port, method, path, body=None, headers=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


def test_server_end_to_end_over_http():
    svc = Service()
    srv = PulseServer(svc, port=0, tick_ms=0).start()
    try:
        now = svc.clock()
        body = "\n".join(f"temp,room=kitchen value={20 + i} {now - (9 - i) * 1000}" for i in range(10)).encode()
        assert http(srv.port, "POST", "/write", body)[1]["accepted"] == 10
        st, res = http(srv.port, "GET", "/query?query=avg_over_time(temp[1m])")
        assert st == 200 and res["data"]["samples"][0]["value"] == pytest.approx(24.5)
        assert http(srv.port, "GET", "/healthz") == (200, {"status": "ok"})
        assert http(srv.port, "GET", "/missing")[0] == 404
    finally:
        srv.stop()


def test_server_rejects_oversized_bodies():
    srv = PulseServer(Service(), port=0, tick_ms=0).start()
    try:
        import http.client

        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
        conn.putrequest("POST", "/write")
        conn.putheader("content-length", str(64 * 1024 * 1024))
        conn.endheaders()
        assert conn.getresponse().status == 413
    finally:
        srv.stop()


def test_server_handles_concurrent_clients():
    svc = Service()
    srv = PulseServer(svc, port=0, tick_ms=0).start()
    errors = []
    now = svc.clock()

    def worker(n):
        try:
            for i in range(20):
                st, _ = http(srv.port, "POST", "/write", f"c,w={n} value={i} {now + i}".encode())
                assert st == 200
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    try:
        threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        assert svc.store.stats()["points"] == 160
    finally:
        srv.stop()


def test_background_ticker_evaluates_rules():
    svc = Service()
    from pulsedb.alerts import Rule

    svc.alerts.add_rule(Rule("Always", "1 > 0"))
    srv = PulseServer(svc, port=0, tick_ms=20).start()
    try:
        import time

        deadline = time.time() + 3
        while time.time() < deadline and not svc.alerts.active():
            time.sleep(0.02)
        assert svc.alerts.active()
    finally:
        srv.stop()
