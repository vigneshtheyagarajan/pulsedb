from __future__ import annotations

from typing import Dict, Optional

from pulsedb.query import Engine
from pulsedb.store import Store

T0 = 1_700_000_000_000


class Clock:
    def __init__(self, now: int = T0) -> None:
        self.now = now

    def __call__(self) -> int:
        return self.now

    def advance(self, ms: int) -> int:
        self.now += ms
        return self.now


def make_store(**kw) -> Store:
    return Store(**kw)


def fill(store: Store, name: str, labels: Optional[Dict[str, str]], values, start: int = T0, step: int = 10_000) -> int:
    """Write values at a fixed step. Returns the timestamp of the last point."""
    ts = start
    for v in values:
        store.write(name, labels, ts, v)
        ts += step
    return ts - step


def engine_with(**series) -> Engine:
    st = Store()
    return Engine(st)
