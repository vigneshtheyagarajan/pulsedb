from __future__ import annotations

import bisect
from typing import Iterator, List, Optional, Tuple

from .encoding import decode, encode
from .model import Point


class Chunk:
    """An immutable compressed run of points."""

    __slots__ = ("data", "count", "min_ts", "max_ts")

    def __init__(self, data: bytes, count: int, min_ts: int, max_ts: int) -> None:
        self.data = data
        self.count = count
        self.min_ts = min_ts
        self.max_ts = max_ts

    @classmethod
    def seal(cls, points: List[Point]) -> "Chunk":
        return cls(encode(points), len(points), points[0][0], points[-1][0])

    def points(self) -> List[Point]:
        return decode(self.data, self.count)

    @property
    def size(self) -> int:
        return len(self.data)


class Series:
    """The points of one series: sealed compressed chunks followed by a small uncompressed head.

    Points normally arrive in time order. A point older than the newest one is accepted while it still falls
    inside the head (sorted insertion); older than that it is refused, because rewriting a sealed chunk would
    make every write potentially expensive. A point with the same timestamp as an existing one replaces it.
    """

    OK = "ok"
    REPLACED = "replaced"
    OUT_OF_ORDER = "out_of_order"

    def __init__(self, chunk_size: int = 120) -> None:
        if chunk_size < 2:
            raise ValueError("chunk_size must be at least 2")
        self.chunk_size = chunk_size
        self.chunks: List[Chunk] = []
        self.head: List[Point] = []
        self._head_ts: List[int] = []
        self.count = 0

    def __len__(self) -> int:
        return self.count

    @property
    def last(self) -> Optional[Point]:
        return self.head[-1] if self.head else (self.chunks[-1].points()[-1] if self.chunks else None)

    @property
    def first_ts(self) -> Optional[int]:
        if self.chunks:
            return self.chunks[0].min_ts
        return self.head[0][0] if self.head else None

    @property
    def last_ts(self) -> Optional[int]:
        if self.head:
            return self.head[-1][0]
        return self.chunks[-1].max_ts if self.chunks else None

    def append(self, ts: int, value: float) -> str:
        head = self.head
        if not head or ts > head[-1][0]:
            if not head and self.chunks and ts <= self.chunks[-1].max_ts:
                return self._into_sealed(ts)
            head.append((ts, value))
            self._head_ts.append(ts)
            self.count += 1
            if len(head) >= self.chunk_size:
                self._seal()
            return self.OK
        i = bisect.bisect_left(self._head_ts, ts)
        if i < len(head) and head[i][0] == ts:
            head[i] = (ts, value)
            return self.REPLACED
        if self.chunks and ts <= self.chunks[-1].max_ts:
            return self.OUT_OF_ORDER
        head.insert(i, (ts, value))
        self._head_ts.insert(i, ts)
        self.count += 1
        return self.OK

    def _into_sealed(self, ts: int) -> str:
        """The head is empty and the point is not newer than the last sealed chunk."""
        return self.OUT_OF_ORDER

    def _seal(self) -> None:
        self.chunks.append(Chunk.seal(self.head))
        self.head = []
        self._head_ts = []

    def range(self, start: int, end: int) -> List[Point]:
        """Points with start <= ts <= end, in time order."""
        out: List[Point] = []
        for c in self.chunks:
            if c.max_ts < start or c.min_ts > end:
                continue
            if start <= c.min_ts and c.max_ts <= end:
                out.extend(c.points())
            else:
                out.extend(p for p in c.points() if start <= p[0] <= end)
        if self.head and self.head[-1][0] >= start and self.head[0][0] <= end:
            lo = bisect.bisect_left(self._head_ts, start)
            hi = bisect.bisect_right(self._head_ts, end)
            out.extend(self.head[lo:hi])
        return out

    def iter_all(self) -> Iterator[Point]:
        for c in self.chunks:
            yield from c.points()
        yield from self.head

    def latest_before(self, ts: int, lookback: int) -> Optional[Point]:
        """The newest point with ts - lookback < point.ts <= ts."""
        if self.head and self.head[0][0] <= ts:
            i = bisect.bisect_right(self._head_ts, ts)
            if i:
                p = self.head[i - 1]
                return p if p[0] > ts - lookback else None
        for c in reversed(self.chunks):
            if c.min_ts > ts:
                continue
            if c.max_ts <= ts - lookback:
                return None
            pts = [p for p in c.points() if p[0] <= ts]
            if pts:
                p = pts[-1]
                return p if p[0] > ts - lookback else None
        return None

    def drop_before(self, cutoff: int) -> int:
        """Delete data older than cutoff. Whole chunks go at once; the head and a straddling chunk are trimmed."""
        removed = 0
        kept: List[Chunk] = []
        for c in self.chunks:
            if c.max_ts < cutoff:
                removed += c.count
            elif c.min_ts < cutoff:
                pts = [p for p in c.points() if p[0] >= cutoff]
                removed += c.count - len(pts)
                if pts:
                    kept.append(Chunk.seal(pts))
            else:
                kept.append(c)
        self.chunks = kept
        if self.head and self.head[0][0] < cutoff:
            i = bisect.bisect_left(self._head_ts, cutoff)
            removed += i
            self.head = self.head[i:]
            self._head_ts = self._head_ts[i:]
        self.count -= removed
        return removed

    def compressed_bytes(self) -> int:
        return sum(c.size for c in self.chunks)

    def raw_bytes(self) -> int:
        return 16 * self.count

    def stats(self) -> Tuple[int, int, int]:
        """(points, chunks, compressed bytes)"""
        return self.count, len(self.chunks), self.compressed_bytes()
