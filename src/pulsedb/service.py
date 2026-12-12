from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Tuple

from .alerts import AlertManager, Notification, Notifier, Rule
from .durable import Durable
from .errors import PulseError
from .lineproto import parse_lines
from .model import parse_duration
from .query import Engine
from .rollup import RollupRule
from .store import Store, WriteResult


def now_ms() -> int:
    return int(time.time() * 1000)


class Service:
    """Everything the server needs: store, query engine, alerts, rollups and optional durability.

    `tick(now)` does the periodic work (rollups, alert evaluation, retention, snapshots). The HTTP server calls it
    from a timer; tests call it directly with a fake clock.
    """

    def __init__(
        self,
        retention_ms: int = 0,
        data_dir: Optional[str] = None,
        notifier: Optional[Notifier] = None,
        repeat_ms: int = 0,
        clock: Callable[[], int] = now_ms,
        lookback_ms: int = 300_000,
        snapshot_every_ms: int = 0,
        max_series: int = 1_000_000,
    ) -> None:
        self.clock = clock
        self.store = Store(retention_ms=retention_ms, max_series=max_series, clock=clock)
        self.engine = Engine(self.store, lookback_ms)
        self.alerts = AlertManager(self.engine, notifier, repeat_ms)
        self.rollups: List[RollupRule] = []
        self.durable: Optional[Durable] = None
        if data_dir:
            self.durable = Durable(self.store, data_dir).open()
        self.snapshot_every_ms = snapshot_every_ms
        self._last_snapshot = clock()
        self.started = clock()
        self.ingested_lines = 0
        self.ingest_errors = 0

    def close(self) -> None:
        if self.durable:
            self.durable.close()

    # ---- ingest ----

    def write_lines(self, text: str, precision: str = "ms") -> Tuple[WriteResult, List[Tuple[int, str]]]:
        samples, errors = parse_lines(text, precision, default_ts=self.clock())
        res = self.store.write_many(samples)
        self.ingested_lines += len(samples)
        self.ingest_errors += len(errors)
        return res, errors

    # ---- queries ----

    def parse_time(self, raw: Optional[str], default: Optional[int] = None) -> int:
        if raw is None or raw == "":
            return self.clock() if default is None else default
        if raw.lstrip("-").isdigit():
            return int(raw)
        if raw.startswith("-") or raw == "now":
            return self.clock() - (parse_duration(raw[1:]) if raw != "now" else 0)
        raise PulseError(f"bad time {raw!r}", "bad_time")

    def parse_step(self, raw: str) -> int:
        return int(raw) if raw.isdigit() else parse_duration(raw)

    # ---- periodic work ----

    def tick(self, now: Optional[int] = None) -> List[Notification]:
        now = self.clock() if now is None else now
        for r in self.rollups:
            r.run(self.store, now)
        sent = self.alerts.evaluate(now)
        if self.store.retention_ms:
            self.store.enforce_retention(now)
        if self.durable and self.snapshot_every_ms and now - self._last_snapshot >= self.snapshot_every_ms:
            self.durable.snapshot()
            self._last_snapshot = now
        return sent

    def status(self) -> Dict[str, object]:
        st: Dict[str, object] = dict(self.store.stats())
        st["uptime_ms"] = self.clock() - self.started
        st["rules"] = len(self.alerts.rules())
        st["alerts_active"] = len(self.alerts.active())
        st["rollups"] = len(self.rollups)
        st["ingested_lines"] = self.ingested_lines
        st["ingest_errors"] = self.ingest_errors
        st["compression_ratio"] = round(self.store.compression_ratio(), 2)
        return st
