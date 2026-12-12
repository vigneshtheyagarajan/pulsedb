from __future__ import annotations

import threading
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .errors import NotFound, OutOfOrder, SeriesLimit
from .index import Index, Matcher
from .model import Labels, Point, SeriesRef, make_labels, series_key, validate_name, validate_sample
from .series import Series

WriteListener = Callable[[SeriesRef, int, float], None]


class SelectedSeries:
    """The points of one series within a time range."""

    __slots__ = ("ref", "points")

    def __init__(self, ref: SeriesRef, points: List[Point]) -> None:
        self.ref = ref
        self.points = points


class WriteResult:
    __slots__ = ("accepted", "replaced", "rejected")

    def __init__(self) -> None:
        self.accepted = 0
        self.replaced = 0
        self.rejected = 0

    def __repr__(self) -> str:
        return f"WriteResult(accepted={self.accepted}, replaced={self.replaced}, rejected={self.rejected})"


class Store:
    """The in-memory database: series, an index over them, retention and rollups."""

    def __init__(
        self,
        retention_ms: int = 0,
        max_series: int = 1_000_000,
        chunk_size: int = 120,
        clock: Optional[Callable[[], int]] = None,
    ) -> None:
        self.retention_ms = retention_ms
        self.max_series = max_series
        self.chunk_size = chunk_size
        self.clock = clock
        self._lock = threading.RLock()
        self._series: Dict[int, Series] = {}
        self._by_key: Dict[str, int] = {}
        self._next_id = 1
        self.index = Index()
        self._listeners: List[WriteListener] = []
        self.counters = {"written": 0, "replaced": 0, "rejected": 0}

    # ---- writing --------------------------------------------------------------------------------

    def lock(self) -> threading.RLock:
        return self._lock

    def subscribe(self, listener: WriteListener) -> Callable[[], None]:
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener) if listener in self._listeners else None

    def _series_for(self, name: str, labels: Labels, create: bool = True) -> Optional[Tuple[SeriesRef, Series]]:
        key = series_key(name, labels)
        sid = self._by_key.get(key)
        if sid is not None:
            return self.index.by_id[sid], self._series[sid]
        if not create:
            return None
        if len(self._series) >= self.max_series:
            raise SeriesLimit(f"series limit of {self.max_series} reached")
        sid = self._next_id
        self._next_id += 1
        ref = SeriesRef(sid, name, labels)
        s = Series(self.chunk_size)
        self._series[sid] = s
        self._by_key[key] = sid
        self.index.add(ref)
        return ref, s

    def write(self, name: str, labels: Optional[Mapping[str, str]], ts: int, value: float, strict: bool = True) -> str:
        """Store one point. Returns 'ok' or 'replaced'. An out-of-order point raises OutOfOrder when strict,
        otherwise it is counted and 'out_of_order' is returned."""
        validate_name(name)
        lab = make_labels(labels)
        ts, value = validate_sample(ts, value)
        with self._lock:
            ref, s = self._series_for(name, lab)  # type: ignore[misc]
            status = s.append(ts, value)
            if status == Series.OUT_OF_ORDER:
                self.counters["rejected"] += 1
                if strict:
                    raise OutOfOrder(f"{ref.key}: point at {ts} is older than the stored data")
                return status
            self.counters["replaced" if status == Series.REPLACED else "written"] += 1
            listeners = list(self._listeners)
        for fn in listeners:
            try:
                fn(ref, ts, value)
            except Exception:
                pass
        return status

    def write_many(self, samples: Iterable[Tuple[str, Optional[Mapping[str, str]], int, float]]) -> WriteResult:
        """Store a batch, skipping bad samples instead of failing the whole batch."""
        res = WriteResult()
        for name, labels, ts, value in samples:
            try:
                st = self.write(name, labels, ts, value, strict=False)
            except Exception:
                res.rejected += 1
                self.counters["rejected"] += 1
                continue
            if st == Series.OK:
                res.accepted += 1
            elif st == Series.REPLACED:
                res.replaced += 1
            else:
                res.rejected += 1
        return res

    # ---- reading --------------------------------------------------------------------------------

    def select(
        self,
        name: Optional[str],
        matchers: Sequence[Matcher],
        start: int,
        end: int,
    ) -> List[SelectedSeries]:
        """Series matching name/matchers with their points in [start, end]. Series with no points are omitted."""
        with self._lock:
            out: List[SelectedSeries] = []
            for ref in self.index.select(name, matchers):
                pts = self._series[ref.id].range(start, end)
                if pts:
                    out.append(SelectedSeries(ref, pts))
            return out

    def instant(self, name: Optional[str], matchers: Sequence[Matcher], ts: int, lookback: int) -> List[Tuple[SeriesRef, Point]]:
        """The latest point of each matching series within (ts - lookback, ts]."""
        with self._lock:
            out = []
            for ref in self.index.select(name, matchers):
                p = self._series[ref.id].latest_before(ts, lookback)
                if p is not None:
                    out.append((ref, p))
            return out

    def get(self, name: str, labels: Optional[Mapping[str, str]] = None) -> Optional[Series]:
        with self._lock:
            found = self._series_for(name, make_labels(labels), create=False)
            return found[1] if found else None

    def series_refs(self, name: Optional[str] = None, matchers: Sequence[Matcher] = ()) -> List[SeriesRef]:
        with self._lock:
            return self.index.select(name, matchers)

    def metric_names(self) -> List[str]:
        with self._lock:
            return self.index.names()

    def label_names(self) -> List[str]:
        with self._lock:
            return self.index.label_names()

    def label_values(self, label: str) -> List[str]:
        with self._lock:
            return self.index.label_values(label)

    def last_timestamp(self) -> Optional[int]:
        with self._lock:
            best = None
            for s in self._series.values():
                t = s.last_ts
                if t is not None and (best is None or t > best):
                    best = t
            return best

    # ---- maintenance ----------------------------------------------------------------------------

    def delete_series(self, name: str, matchers: Sequence[Matcher] = ()) -> int:
        """Remove every series of a metric matching the matchers. Returns how many were removed."""
        with self._lock:
            refs = self.index.select(name, matchers)
            for ref in refs:
                self._remove(ref)
            return len(refs)

    def _remove(self, ref: SeriesRef) -> None:
        self.index.remove(ref)
        self._series.pop(ref.id, None)
        self._by_key.pop(ref.key, None)

    def enforce_retention(self, now: Optional[int] = None) -> Tuple[int, int]:
        """Drop points older than the retention period and series left empty. Returns (points, series)."""
        if self.retention_ms <= 0:
            return 0, 0
        if now is None:
            if self.clock is None:
                raise NotFound("no clock configured; pass `now`")
            now = self.clock()
        cutoff = now - self.retention_ms
        points = 0
        gone = 0
        with self._lock:
            for sid, s in list(self._series.items()):
                points += s.drop_before(cutoff)
                if len(s) == 0:
                    self._remove(self.index.by_id[sid])
                    gone += 1
        return points, gone

    # ---- statistics -----------------------------------------------------------------------------

    def stats(self) -> Dict[str, int]:
        with self._lock:
            points = chunks = comp = 0
            for s in self._series.values():
                p, c, b = s.stats()
                points += p
                chunks += c
                comp += b
            sealed_points = sum(c.count for s in self._series.values() for c in s.chunks)
            return {
                "series": len(self._series),
                "points": points,
                "chunks": chunks,
                "compressed_bytes": comp,
                "sealed_points": sealed_points,
                "written": self.counters["written"],
                "replaced": self.counters["replaced"],
                "rejected": self.counters["rejected"],
            }

    def compression_ratio(self) -> float:
        """Raw bytes over compressed bytes for sealed chunks only."""
        st = self.stats()
        if st["compressed_bytes"] == 0:
            return 1.0
        return (16 * st["sealed_points"]) / st["compressed_bytes"]
