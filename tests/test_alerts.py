from __future__ import annotations

import pytest

from pulsedb.alerts import AlertManager, FIRING, PENDING, Notification, Rule
from pulsedb.errors import NotFound, ParseError, PulseError
from pulsedb.index import Matcher
from pulsedb.query import Engine
from pulsedb.store import Store

from helpers import T0


class Env:
    def __init__(self, repeat_ms=0):
        self.store = Store()
        self.engine = Engine(self.store, lookback_ms=60_000)
        self.sent = []
        self.mgr = AlertManager(self.engine, self.sent.append, repeat_ms=repeat_ms)

    def put(self, host, ts, v, name="cpu"):
        self.store.write(name, {"host": host}, ts, v)

    def step(self, ts, **values):
        for host, v in values.items():
            self.put(host, ts, v)
        return self.mgr.evaluate(ts)


def kinds(notes):
    return [(n.kind, n.alert["labels"].get("host")) for n in notes]


def rule(**kw):
    kw.setdefault("name", "HighCpu")
    kw.setdefault("expr", "cpu > 0.9")
    return Rule(**kw)


def test_rule_validation():
    with pytest.raises(PulseError):
        Rule("", "cpu > 1")
    with pytest.raises(PulseError):
        Rule("has space", "cpu > 1")
    with pytest.raises(PulseError):
        Rule("ok", "cpu > 1", for_ms=-1)
    with pytest.raises(ParseError):
        Rule("ok", "cpu >")


def test_rule_from_dict():
    r = Rule.from_dict({"name": "R", "expr": "cpu > 1", "for": "2m", "labels": {"severity": "page"}, "annotations": {"summary": "hot"}})
    assert r.for_ms == 120_000 and r.labels == {"severity": "page"} and r.annotations == {"summary": "hot"}
    assert Rule.from_dict({"name": "R", "expr": "cpu", "for": 5000}).for_ms == 5000
    assert Rule.from_dict({"name": "R", "expr": "cpu"}).for_ms == 0
    with pytest.raises(PulseError):
        Rule.from_dict({"name": "R"})
    with pytest.raises(PulseError):
        Rule.from_dict("nope")
    assert Rule.from_dict({"name": "R", "expr": "cpu"}).to_dict()["name"] == "R"


def test_fires_immediately_without_a_for_duration():
    e = Env()
    e.mgr.add_rule(rule())
    assert e.step(T0, a=0.5) == []
    notes = e.step(T0 + 10_000, a=0.95)
    assert kinds(notes) == [("firing", "a")]
    assert notes[0].alert["state"] == FIRING and notes[0].alert["value"] == 0.95


def test_pending_until_the_for_duration_has_elapsed():
    e = Env()
    e.mgr.add_rule(rule(for_ms=30_000))
    assert e.step(T0, a=0.95) == []
    assert e.mgr.active()[0].state == PENDING
    assert e.step(T0 + 10_000, a=0.95) == []
    assert e.step(T0 + 20_000, a=0.95) == []
    notes = e.step(T0 + 30_000, a=0.95)
    assert kinds(notes) == [("firing", "a")]
    assert e.mgr.active()[0].fired_at == T0 + 30_000


def test_a_blip_shorter_than_for_never_notifies():
    e = Env()
    e.mgr.add_rule(rule(for_ms=30_000))
    e.step(T0, a=0.95)
    e.step(T0 + 10_000, a=0.2)
    assert e.mgr.active() == []
    e.step(T0 + 20_000, a=0.95)
    assert e.step(T0 + 40_000, a=0.95) == []  # the clock restarted at T0+20s
    assert e.sent == []


def test_resolved_notification_follows_firing():
    e = Env()
    e.mgr.add_rule(rule())
    e.step(T0, a=0.95)
    notes = e.step(T0 + 10_000, a=0.1)
    assert kinds(notes) == [("resolved", "a")]
    assert e.mgr.active() == []
    assert [n.kind for n in e.sent] == ["firing", "resolved"]


def test_no_resolved_notification_for_an_alert_that_never_fired():
    e = Env()
    e.mgr.add_rule(rule(for_ms=60_000))
    e.step(T0, a=0.95)
    assert e.step(T0 + 10_000, a=0.1) == []


def test_firing_alert_is_notified_once_not_every_evaluation():
    e = Env()
    e.mgr.add_rule(rule())
    for i in range(5):
        e.step(T0 + i * 10_000, a=0.95)
    assert [n.kind for n in e.sent] == ["firing"]


def test_repeat_notifications():
    e = Env(repeat_ms=60_000)
    e.mgr.add_rule(rule())
    for i in range(0, 14):
        e.step(T0 + i * 10_000, a=0.95)
    assert [n.kind for n in e.sent] == ["firing", "repeat", "repeat"]
    assert e.sent[1].ts == T0 + 60_000 and e.sent[2].ts == T0 + 120_000


def test_each_series_is_its_own_alert():
    e = Env()
    e.mgr.add_rule(rule())
    notes = e.step(T0, a=0.95, b=0.5, c=0.99)
    assert sorted(kinds(notes)) == [("firing", "a"), ("firing", "c")]
    notes = e.step(T0 + 10_000, a=0.95, b=0.95, c=0.1)
    assert sorted(kinds(notes)) == [("firing", "b"), ("resolved", "c")]


def test_rule_labels_are_added_and_name_is_dropped():
    e = Env()
    e.mgr.add_rule(rule(labels={"severity": "page"}))
    n = e.step(T0, a=0.95)[0]
    assert n.alert["labels"] == {"host": "a", "severity": "page"}
    assert n.alert["rule"] == "HighCpu"


def test_annotations_travel_with_notifications():
    e = Env()
    e.mgr.add_rule(rule(annotations={"summary": "cpu is high"}))
    assert e.step(T0, a=0.95)[0].annotations == {"summary": "cpu is high"}
    assert e.step(T0 + 1, a=0.0)[0].to_dict()["annotations"] == {"summary": "cpu is high"}


def test_scalar_expression_fires_when_nonzero():
    e = Env()
    e.mgr.add_rule(rule(name="Always", expr="1 > 0"))
    assert kinds(e.mgr.evaluate(T0)) == [("firing", None)]
    e.mgr.add_rule(rule(name="Never", expr="1 < 0"))
    assert e.mgr.evaluate(T0 + 1) == []


def test_aggregate_alert():
    e = Env()
    e.mgr.add_rule(rule(name="FleetHot", expr="avg(cpu) > 0.8"))
    assert e.step(T0, a=0.9, b=0.5) == []
    notes = e.step(T0 + 10_000, a=0.95, b=0.9)
    assert len(notes) == 1 and notes[0].alert["labels"] == {}


def test_missing_data_resolves_alerts_through_the_lookback():
    e = Env()
    e.mgr.add_rule(rule())
    e.step(T0, a=0.95)
    notes = e.mgr.evaluate(T0 + 120_000)  # no samples inside the 60s lookback any more
    assert kinds(notes) == [("resolved", "a")]


def test_absent_alert():
    e = Env()
    e.mgr.add_rule(rule(name="Gone", expr="absent(cpu)"))
    assert kinds(e.mgr.evaluate(T0)) == [("firing", None)]
    e.put("a", T0 + 10_000, 0.1)
    assert kinds(e.mgr.evaluate(T0 + 10_000)) == [("resolved", None)]


def test_query_errors_are_recorded_not_raised():
    e = Env()
    e.mgr.add_rule(rule(name="Bad", expr="cpu[5m] + 1"))
    assert e.mgr.evaluate(T0) == []
    r = e.mgr.rules()[0]
    assert r.last_error and r.last_eval == T0 and r.evaluations == 1
    e.mgr.evaluate(T0 + 1)
    assert r.evaluations == 2


def test_a_failing_rule_does_not_stop_the_others():
    e = Env()
    e.mgr.add_rule(rule(name="A_bad", expr="cpu[5m] + 1"))
    e.mgr.add_rule(rule(name="B_good"))
    notes = e.step(T0, a=0.95)
    assert [n.alert["rule"] for n in notes] == ["B_good"]


def test_a_failing_notifier_is_counted_and_ignored():
    e = Env()

    def boom(n):
        raise RuntimeError("webhook down")

    e.mgr.notifier = boom
    e.mgr.add_rule(rule())
    assert len(e.step(T0, a=0.95)) == 1
    assert e.mgr.notify_errors == 1


def test_removing_a_rule_discards_its_alerts():
    e = Env()
    e.mgr.add_rule(rule())
    e.step(T0, a=0.95)
    e.mgr.remove_rule("HighCpu")
    assert e.mgr.active() == [] and e.mgr.rules() == []
    with pytest.raises(NotFound):
        e.mgr.remove_rule("HighCpu")


def test_replacing_a_rule_keeps_running_alerts():
    e = Env()
    e.mgr.add_rule(rule())
    e.step(T0, a=0.95)
    e.mgr.add_rule(rule(annotations={"v": "2"}))
    assert e.step(T0 + 10_000, a=0.95) == []  # still the same alert, not re-notified


# --- silences -----------------------------------------------------------------------------------


def test_silence_suppresses_notifications_but_not_state():
    e = Env()
    e.mgr.add_rule(rule())
    e.mgr.add_silence([Matcher("host", "=", "a")], T0, T0 + 100_000)
    assert e.step(T0 + 10_000, a=0.95, b=0.95) and kinds(e.sent) == [("firing", "b")]
    assert len(e.mgr.active()) == 2
    assert all(a.state == FIRING for a in e.mgr.active())


def test_silence_by_alert_name():
    e = Env()
    e.mgr.add_rule(rule())
    e.mgr.add_silence([Matcher("alertname", "=", "HighCpu")], T0, T0 + 100_000)
    assert e.step(T0, a=0.95) == []


def test_silence_expiry_sends_the_pending_firing_notification():
    e = Env()
    e.mgr.add_rule(rule())
    e.mgr.add_silence([Matcher("host", "=~", ".*")], T0, T0 + 30_000)
    for i in range(3):
        assert e.step(T0 + i * 10_000, a=0.95) == []
    notes = e.step(T0 + 30_000, a=0.95)
    assert kinds(notes) == [("firing", "a")]


def test_silence_has_not_started_yet():
    e = Env()
    e.mgr.add_rule(rule())
    e.mgr.add_silence([Matcher("host", "=", "a")], T0 + 100_000, T0 + 200_000)
    assert len(e.step(T0, a=0.95)) == 1


def test_resolving_while_silenced_sends_nothing():
    e = Env()
    e.mgr.add_rule(rule())
    e.step(T0, a=0.95)
    e.mgr.add_silence([Matcher("host", "=", "a")], T0, T0 + 100_000)
    assert e.step(T0 + 10_000, a=0.1) == []


def test_silence_validation_and_management():
    e = Env()
    with pytest.raises(PulseError):
        e.mgr.add_silence([], T0, T0 + 1)
    with pytest.raises(PulseError):
        e.mgr.add_silence([Matcher("a", "=", "b")], T0 + 5, T0 + 5)
    s1 = e.mgr.add_silence([Matcher("a", "=", "b")], T0, T0 + 10, "first")
    s2 = e.mgr.add_silence([Matcher("a", "=", "c")], T0, T0 + 1000)
    assert (s1.id, s2.id) == (1, 2)
    assert [s.id for s in e.mgr.silences()] == [1, 2]
    assert [s.id for s in e.mgr.silences(T0 + 500)] == [2]
    assert s1.to_dict()["comment"] == "first"
    e.mgr.remove_silence(1)
    with pytest.raises(NotFound):
        e.mgr.remove_silence(1)


def test_history_is_capped_and_ordered():
    e = Env()
    e.mgr._history_cap = 5
    e.mgr.add_rule(rule())
    for i in range(10):
        e.step(T0 + i * 20_000, a=0.95 if i % 2 == 0 else 0.1)
    h = e.mgr.history()
    assert len(h) == 5
    assert [x["ts"] for x in h] == sorted(x["ts"] for x in h)
    assert len(e.mgr.history(2)) == 2


def test_notification_repr_and_dict():
    n = Notification("firing", {"rule": "R", "labels": {"a": "b"}}, 5, {})
    assert "firing" in repr(n) and n.to_dict()["ts"] == 5
