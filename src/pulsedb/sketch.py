"""A DDSketch: a mergeable quantile sketch with a guaranteed relative error.

Values are mapped to logarithmic buckets of ratio gamma = (1 + a) / (1 - a), so any reported quantile is within a
factor of (1 +/- a) of the true one regardless of the data distribution. Sketches with the same accuracy can be
merged, which is what makes them useful for rollups across series and time.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Optional


class DDSketch:
    def __init__(self, relative_accuracy: float = 0.01) -> None:
        if not 0 < relative_accuracy < 1:
            raise ValueError("relative_accuracy must be between 0 and 1")
        self.alpha = relative_accuracy
        self.gamma = (1 + relative_accuracy) / (1 - relative_accuracy)
        self._log_gamma = math.log(self.gamma)
        self._pos: Dict[int, int] = {}
        self._neg: Dict[int, int] = {}
        self._zero = 0
        self.count = 0
        self.sum = 0.0
        self.min = math.inf
        self.max = -math.inf

    def _key(self, x: float) -> int:
        return math.ceil(math.log(x) / self._log_gamma)

    def _value(self, key: int) -> float:
        # the bucket's representative value, chosen so the relative error is at most alpha
        return 2 * (self.gamma ** key) / (self.gamma + 1)

    def add(self, x: float, weight: int = 1) -> None:
        if weight < 1:
            raise ValueError("weight must be positive")
        if math.isnan(x) or math.isinf(x):
            raise ValueError("cannot add NaN or infinity")
        if x > 0:
            k = self._key(x)
            self._pos[k] = self._pos.get(k, 0) + weight
        elif x < 0:
            k = self._key(-x)
            self._neg[k] = self._neg.get(k, 0) + weight
        else:
            self._zero += weight
        self.count += weight
        self.sum += x * weight
        if x < self.min:
            self.min = x
        if x > self.max:
            self.max = x

    def extend(self, xs: Iterable[float]) -> None:
        for x in xs:
            self.add(x)

    def merge(self, other: "DDSketch") -> None:
        if abs(other.alpha - self.alpha) > 1e-12:
            raise ValueError("cannot merge sketches with different accuracy")
        for k, c in other._pos.items():
            self._pos[k] = self._pos.get(k, 0) + c
        for k, c in other._neg.items():
            self._neg[k] = self._neg.get(k, 0) + c
        self._zero += other._zero
        self.count += other.count
        self.sum += other.sum
        self.min = min(self.min, other.min)
        self.max = max(self.max, other.max)

    def quantile(self, q: float) -> Optional[float]:
        """The q-quantile (0..1), or None for an empty sketch. q=0 and q=1 return the exact min and max."""
        if not 0 <= q <= 1:
            raise ValueError("q must be between 0 and 1")
        if self.count == 0:
            return None
        if q == 0:
            return self.min
        if q == 1:
            return self.max
        rank = q * (self.count - 1)
        seen = 0
        # ascending order: most negative first (largest key of the negative side), zeros, then positives
        for k in sorted(self._neg, reverse=True):
            seen += self._neg[k]
            if seen > rank:
                return self._clamp(-self._value(k))
        seen += self._zero
        if seen > rank:
            return self._clamp(0.0)
        for k in sorted(self._pos):
            seen += self._pos[k]
            if seen > rank:
                return self._clamp(self._value(k))
        return self.max

    def _clamp(self, v: float) -> float:
        return min(max(v, self.min), self.max)

    @property
    def mean(self) -> Optional[float]:
        return self.sum / self.count if self.count else None

    def buckets(self) -> int:
        return len(self._pos) + len(self._neg) + (1 if self._zero else 0)

    def to_dict(self) -> dict:
        return {
            "alpha": self.alpha,
            "pos": {str(k): c for k, c in self._pos.items()},
            "neg": {str(k): c for k, c in self._neg.items()},
            "zero": self._zero,
            "count": self.count,
            "sum": self.sum,
            "min": None if self.count == 0 else self.min,
            "max": None if self.count == 0 else self.max,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DDSketch":
        s = cls(d["alpha"])
        s._pos = {int(k): c for k, c in d["pos"].items()}
        s._neg = {int(k): c for k, c in d["neg"].items()}
        s._zero = d["zero"]
        s.count = d["count"]
        s.sum = d["sum"]
        if s.count:
            s.min = d["min"]
            s.max = d["max"]
        return s
