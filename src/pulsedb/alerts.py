from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .errors import NotFound, PulseError, QueryError
from .index import Matcher
from .model import NAME_LABEL, parse_duration
from .query import Engine, LabelSet, Sample, parse

PENDING = "pending"
FIRING = "firing"


class Rule:
    """An alert rule: fire for every series the expression returns, once it has returned it for `for_ms`."""

    def __init__(
        self,
        name: str,
        expr: str,
        for_ms: int = 0,
        labels: Optional[Dict[str, str]] = None,
        annotations: Optional[Dict[str, str]] = None,
    ) -> None:
        if not name or any(c.isspace() for c in name) or len(name) > 100:
            raise PulseError(f"invalid rule name {name!r}", "invalid_rule")
        if for_ms < 0:
            raise PulseError("'for' must not be negative", "invalid_rule")
        parse(expr)  # fail early on a bad expression
        self.name = name
        self.expr = expr
        self.for_ms = for_ms
        self.labels = dict(labels or {})
        self.annotations = dict(annotations or {})
        self.last_error: Optional[str] = None
        self.last_eval: Optional[int] = None
        self.evaluations = 0

    @classmethod
    def from_dict(cls, d: dict) -> "Rule":
        if not isinstance(d, dict) or "name" not in d or "expr" not in d:
            raise PulseError("a rule needs 'name' and 'expr'", "invalid_rule")
        f = d.get("for", 0)
        for_ms = f if isinstance(f, int) else parse_duration(str(f)) if f else 0
        return cls(str(d["name"]), str(d["expr"]), for_ms, d.get("labels"), d.get("annotations"))

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "expr": self.expr,
            "for_ms": self.for_ms,
            "labels": self.labels,
            "annotations": self.annotations,
            "last_error": self.last_error,
            "last_eval": self.last_eval,
        }


class Alert:
    __slots__ = ("rule", "labels", "state", "active_since", "fired_at", "value", "last_notified", "notified")

    def __init__(self, rule: str, labels: LabelSet, active_since: int, value: float) -> None:
        self.rule = rule
        self.labels = labels
        self.state = PENDING
        self.active_since = active_since
        self.fired_at: Optional[int] = None
        self.value = value
        self.last_notified: Optional[int] = None
        self.notified = False

    def to_dict(self) -> dict:
        return {
            "rule": self.rule,
            "labels": dict(self.labels),
            "state": self.state,
            "active_since": self.active_since,
            "fired_at": self.fired_at,
            "value": self.value,
        }


class Notification:
    """What a notifier receives: an alert that started firing, keeps firing (a repeat), or resolved."""

    __slots__ = ("kind", "alert", "ts", "annotations")

    def __init__(self, kind: str, alert: dict, ts: int, annotations: Dict[str, str]) -> None:
        self.kind = kind  # "firing" | "repeat" | "resolved"
        self.alert = alert
        self.ts = ts
        self.annotations = annotations

    def to_dict(self) -> dict:
        return {"kind": self.kind, "alert": self.alert, "ts": self.ts, "annotations": self.annotations}

    def __repr__(self) -> str:
        return f"Notification({self.kind}, {self.alert['rule']}, {self.alert['labels']})"


class Silence:
    def __init__(self, sid: int, matchers: List[Matcher], starts: int, ends: int, comment: str = "") -> None:
        self.id = sid
        self.matchers = matchers
        self.starts = starts
        self.ends = ends
        self.comment = comment

    def active(self, now: int) -> bool:
        return self.starts <= now < self.ends

    def matches(self, labels: Dict[str, str]) -> bool:
        return all(m.matches_value(labels.get(m.label)) for m in self.matchers)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "matchers": [repr(m) for m in self.matchers],
            "starts": self.starts,
            "ends": self.ends,
            "comment": self.comment,
        }


Notifier = Callable[[Notification], None]
Key = Tuple[str, LabelSet]


class AlertManager:
    def __init__(self, engine: Engine, notifier: Optional[Notifier] = None, repeat_ms: int = 0, history: int = 200) -> None:
        self.engine = engine
        self.notifier = notifier
        self.repeat_ms = repeat_ms
        self._rules: Dict[str, Rule] = {}
        self._alerts: Dict[Key, Alert] = {}
        self._silences: Dict[int, Silence] = {}
        self._next_silence = 1
        self._history: List[dict] = []
        self._history_cap = history
        self.notify_errors = 0

    # ---- rules ----

    def add_rule(self, rule: Rule) -> None:
        self._rules[rule.name] = rule

    def remove_rule(self, name: str) -> None:
        if name not in self._rules:
            raise NotFound(f"no rule {name!r}")
        del self._rules[name]
        for key in [k for k in self._alerts if k[0] == name]:
            del self._alerts[key]

    def rules(self) -> List[Rule]:
        return [self._rules[k] for k in sorted(self._rules)]

    # ---- silences ----

    def add_silence(self, matchers: Sequence[Matcher], starts: int, ends: int, comment: str = "") -> Silence:
        if ends <= starts:
            raise PulseError("a silence must end after it starts", "invalid_silence")
        if not matchers:
            raise PulseError("a silence needs at least one matcher", "invalid_silence")
        s = Silence(self._next_silence, list(matchers), starts, ends, comment)
        self._next_silence += 1
        self._silences[s.id] = s
        return s

    def remove_silence(self, sid: int) -> None:
        if sid not in self._silences:
            raise NotFound(f"no silence {sid}")
        del self._silences[sid]

    def silences(self, now: Optional[int] = None) -> List[Silence]:
        out = list(self._silences.values())
        if now is not None:
            out = [s for s in out if s.ends > now]
        return sorted(out, key=lambda s: s.id)

    def _silenced(self, labels: Dict[str, str], rule: str, now: int) -> bool:
        merged = dict(labels)
        merged["alertname"] = rule
        return any(s.active(now) and s.matches(merged) for s in self._silences.values())

    # ---- evaluation ----

    def evaluate(self, now: int) -> List[Notification]:
        """Evaluate every rule at `now` and return the notifications sent."""
        sent: List[Notification] = []
        for rule in self.rules():
            rule.last_eval = now
            rule.evaluations += 1
            try:
                result = self.engine.instant(rule.expr, now)
            except PulseError as exc:
                rule.last_error = str(exc)
                continue
            rule.last_error = None
            if isinstance(result, float):
                samples = [Sample((), result)] if result != 0 else []
            else:
                samples = result
            seen = set()
            for s in samples:
                labels = {k: v for k, v in s.labels if k != NAME_LABEL}
                labels.update(rule.labels)
                key: Key = (rule.name, tuple(sorted(labels.items())))
                seen.add(key)
                sent.extend(self._observe(rule, key, labels, s.value, now))
            for key in [k for k in self._alerts if k[0] == rule.name and k not in seen]:
                sent.extend(self._clear(rule, key, now))
        return sent

    def _observe(self, rule: Rule, key: Key, labels: Dict[str, str], value: float, now: int) -> List[Notification]:
        out: List[Notification] = []
        alert = self._alerts.get(key)
        if alert is None:
            alert = Alert(rule.name, key[1], now, value)
            self._alerts[key] = alert
        alert.value = value
        if alert.state == PENDING and now - alert.active_since >= rule.for_ms:
            alert.state = FIRING
            alert.fired_at = now
        if alert.state != FIRING:
            return out
        if self._silenced(labels, rule.name, now):
            return out
        if not alert.notified:
            out.append(self._notify("firing", rule, alert, now))
            alert.notified = True
            alert.last_notified = now
        elif self.repeat_ms and alert.last_notified is not None and now - alert.last_notified >= self.repeat_ms:
            out.append(self._notify("repeat", rule, alert, now))
            alert.last_notified = now
        return out

    def _clear(self, rule: Rule, key: Key, now: int) -> List[Notification]:
        alert = self._alerts.pop(key)
        if alert.state != FIRING or not alert.notified:
            return []
        if self._silenced(dict(alert.labels), rule.name, now):
            return []
        return [self._notify("resolved", rule, alert, now)]

    def _notify(self, kind: str, rule: Rule, alert: Alert, now: int) -> Notification:
        n = Notification(kind, alert.to_dict(), now, dict(rule.annotations))
        self._history.append(n.to_dict())
        if len(self._history) > self._history_cap:
            del self._history[0 : len(self._history) - self._history_cap]
        if self.notifier is not None:
            try:
                self.notifier(n)
            except Exception:
                self.notify_errors += 1
        return n

    # ---- views ----

    def active(self) -> List[Alert]:
        return sorted(self._alerts.values(), key=lambda a: (a.rule, a.labels))

    def history(self, limit: int = 50) -> List[dict]:
        return self._history[-limit:]
