from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from .errors import PulseError
from .functions import RANGE_FUNCS
from .index import Matcher
from .model import Point, validate_name
from .store import Store

#: aggregation names accepted by a rollup, mapped to the range function that computes them
ROLLUP_FUNCS = {
    "avg": "avg_over_time",
    "sum": "sum_over_time",
    "min": "min_over_time",
    "max": "max_over_time",
    "count": "count_over_time",
    "last": "last_over_time",
    "first": "first_over_time",
}


class RollupRule:
    """Downsample a metric into fixed buckets, writing one point per bucket to a new series.

    Only complete buckets are written. Each run continues from where the last one stopped, so running it every
    few seconds does the work once. The bucket timestamp is the start of the bucket.
    """

    def __init__(
        self,
        source: str,
        step_ms: int,
        func: str = "avg",
        target: Optional[str] = None,
        matchers: Sequence[Matcher] = (),
    ) -> None:
        if step_ms <= 0:
            raise PulseError("rollup step must be positive", "invalid_rollup")
        if func not in ROLLUP_FUNCS:
            raise PulseError(f"unknown rollup function {func!r}; use one of {sorted(ROLLUP_FUNCS)}", "invalid_rollup")
        self.source = validate_name(source)
        self.step_ms = step_ms
        self.func = func
        self.target = validate_name(target or f"{source}:{step_ms // 1000}s:{func}")
        if self.target == self.source:
            raise PulseError("a rollup cannot write to its own source", "invalid_rollup")
        self.matchers = list(matchers)
        self.watermark: Optional[int] = None
        self.written = 0

    def run(self, store: Store, now: int) -> int:
        """Write every complete bucket that ends at or before `now`. Returns the number of points written."""
        end = (now // self.step_ms) * self.step_ms
        start = self.watermark
        if start is None:
            first = None
            for ref in store.series_refs(self.source, self.matchers):
                s = store.get(ref.name, ref.as_dict(with_name=False))
                if s is not None and s.first_ts is not None and (first is None or s.first_ts < first):
                    first = s.first_ts
            if first is None:
                return 0
            start = (first // self.step_ms) * self.step_ms
        if end <= start:
            return 0
        fn = RANGE_FUNCS[ROLLUP_FUNCS[self.func]]
        n = 0
        for sel in store.select(self.source, self.matchers, start, end - 1):
            buckets: Dict[int, List[Point]] = {}
            for p in sel.points:
                buckets.setdefault((p[0] // self.step_ms) * self.step_ms, []).append(p)
            labels = sel.ref.as_dict(with_name=False)
            for b in sorted(buckets):
                v = fn(buckets[b])
                if v is None:
                    continue
                store.write(self.target, labels, b, v, strict=False)
                n += 1
        self.watermark = end
        self.written += n
        return n
