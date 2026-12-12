from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .errors import ParseError
from .model import NAME_LABEL, SeriesRef

OPS = ("=", "!=", "=~", "!~")


class Matcher:
    """A label predicate: label OP value. A missing label is treated as the empty string."""

    __slots__ = ("label", "op", "value", "_re")

    def __init__(self, label: str, op: str, value: str) -> None:
        if op not in OPS:
            raise ParseError(f"unknown matcher operator {op!r}")
        self.label = label
        self.op = op
        self.value = value
        self._re = None
        if op in ("=~", "!~"):
            try:
                self._re = re.compile(f"(?:{value})\\Z")
            except re.error as exc:
                raise ParseError(f"bad regular expression {value!r}: {exc}")

    def matches_value(self, v: Optional[str]) -> bool:
        v = "" if v is None else v
        if self.op == "=":
            return v == self.value
        if self.op == "!=":
            return v != self.value
        assert self._re is not None
        found = self._re.match(v) is not None
        return found if self.op == "=~" else not found

    def matches(self, ref: SeriesRef) -> bool:
        return self.matches_value(ref.label(self.label))

    @property
    def matches_empty(self) -> bool:
        """True if a series lacking the label satisfies the matcher."""
        return self.matches_value("")

    def __repr__(self) -> str:
        return f'{self.label}{self.op}"{self.value}"'

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Matcher) and (self.label, self.op, self.value) == (other.label, other.op, other.value)

    def __hash__(self) -> int:
        return hash((self.label, self.op, self.value))


class Index:
    """Inverted index from (label, value) to the series that carry it."""

    def __init__(self) -> None:
        self.by_id: Dict[int, SeriesRef] = {}
        self.by_name: Dict[str, Set[int]] = {}
        self.postings: Dict[Tuple[str, str], Set[int]] = {}
        self.label_values_map: Dict[str, Set[str]] = {}

    def __len__(self) -> int:
        return len(self.by_id)

    def add(self, ref: SeriesRef) -> None:
        self.by_id[ref.id] = ref
        self.by_name.setdefault(ref.name, set()).add(ref.id)
        for k, v in ref.labels:
            self.postings.setdefault((k, v), set()).add(ref.id)
            self.label_values_map.setdefault(k, set()).add(v)

    def remove(self, ref: SeriesRef) -> None:
        self.by_id.pop(ref.id, None)
        ids = self.by_name.get(ref.name)
        if ids is not None:
            ids.discard(ref.id)
            if not ids:
                del self.by_name[ref.name]
        for k, v in ref.labels:
            bucket = self.postings.get((k, v))
            if bucket is not None:
                bucket.discard(ref.id)
                if not bucket:
                    del self.postings[(k, v)]
                    vals = self.label_values_map.get(k)
                    if vals is not None:
                        vals.discard(v)
                        if not vals:
                            del self.label_values_map[k]

    def names(self) -> List[str]:
        return sorted(self.by_name)

    def label_names(self) -> List[str]:
        return sorted(self.label_values_map)

    def label_values(self, label: str) -> List[str]:
        if label == NAME_LABEL:
            return self.names()
        return sorted(self.label_values_map.get(label, ()))

    def select(self, name: Optional[str], matchers: Iterable[Matcher] = ()) -> List[SeriesRef]:
        """Series with the given name (or any name if None) that satisfy every matcher. Sorted by key."""
        matchers = list(matchers)
        name_matchers = [m for m in matchers if m.label == NAME_LABEL]
        others = [m for m in matchers if m.label != NAME_LABEL]

        if name is not None:
            candidates: Set[int] = set(self.by_name.get(name, ()))
        else:
            candidates = set(self.by_id)
        if not candidates:
            return []

        # positive equality matchers narrow candidates through the postings lists cheaply
        for m in others:
            if m.op == "=" and m.value != "":
                candidates &= self.postings.get((m.label, m.value), set())
                if not candidates:
                    return []

        out: List[SeriesRef] = []
        for sid in candidates:
            ref = self.by_id[sid]
            if all(m.matches(ref) for m in name_matchers) and all(m.matches(ref) for m in others):
                out.append(ref)
        out.sort(key=lambda r: r.key)
        return out
