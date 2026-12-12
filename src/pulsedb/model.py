from __future__ import annotations

import math
import re
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .errors import InvalidName, InvalidSample, ParseError

Labels = Tuple[Tuple[str, str], ...]
Point = Tuple[int, float]

NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:]*$")
LABEL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
MAX_NAME = 200
MAX_LABELS = 32
MAX_LABEL_VALUE = 200
NAME_LABEL = "__name__"

#: timestamps are milliseconds since the epoch; refuse values that are clearly in another unit
MIN_TS = 0
MAX_TS = 253_402_300_799_999  # 9999-12-31


def validate_name(name: str) -> str:
    if not isinstance(name, str) or not NAME_RE.match(name) or len(name) > MAX_NAME:
        raise InvalidName(f"invalid metric name {name!r}")
    return name


def make_labels(labels: Optional[Mapping[str, str]] = None) -> Labels:
    """Validate and canonicalise labels into a sorted tuple (hashable, order independent)."""
    if not labels:
        return ()
    if len(labels) > MAX_LABELS:
        raise InvalidName(f"too many labels ({len(labels)} > {MAX_LABELS})")
    out = []
    for k, v in labels.items():
        if not isinstance(k, str) or not LABEL_RE.match(k) or k == NAME_LABEL:
            raise InvalidName(f"invalid label name {k!r}")
        v = str(v)
        if len(v) > MAX_LABEL_VALUE or any(ord(c) < 32 for c in v):
            raise InvalidName(f"invalid value for label {k!r}")
        if v == "":
            continue  # an empty label value is the same as no label
        out.append((k, v))
    out.sort()
    return tuple(out)


def validate_sample(ts: int, value: float) -> Tuple[int, float]:
    if isinstance(ts, bool) or not isinstance(ts, int):
        if isinstance(ts, float) and ts == int(ts):
            ts = int(ts)
        else:
            raise InvalidSample(f"timestamp must be an integer number of milliseconds, got {ts!r}")
    if ts < MIN_TS or ts > MAX_TS:
        raise InvalidSample(f"timestamp {ts} out of range")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise InvalidSample(f"value must be a number, got {value!r}")
    if math.isinf(value):
        raise InvalidSample("infinite values are not stored")
    return ts, value


def series_key(name: str, labels: Labels) -> str:
    """The canonical text form: name{a="1",b="2"}"""
    if not labels:
        return name
    inner = ",".join(f'{k}="{_escape(v)}"' for k, v in labels)
    return f"{name}{{{inner}}}"


def _escape(v: str) -> str:
    return v.replace("\\", "\\\\").replace('"', '\\"')


def parse_series_key(text: str) -> Tuple[str, Labels]:
    """Inverse of series_key."""
    text = text.strip()
    brace = text.find("{")
    if brace < 0:
        return validate_name(text), ()
    if not text.endswith("}"):
        raise ParseError("series key must end with '}'")
    name = validate_name(text[:brace])
    body = text[brace + 1 : -1]
    labels: Dict[str, str] = {}
    i = 0
    n = len(body)
    while i < n:
        eq = body.find("=", i)
        if eq < 0:
            raise ParseError("expected '=' in labels", i)
        key = body[i:eq].strip()
        if eq + 1 >= n or body[eq + 1] != '"':
            raise ParseError("label values must be quoted", eq + 1)
        j = eq + 2
        chars: List[str] = []
        while j < n and body[j] != '"':
            if body[j] == "\\" and j + 1 < n:
                j += 1
            chars.append(body[j])
            j += 1
        if j >= n:
            raise ParseError("unterminated label value", eq)
        labels[key] = "".join(chars)
        i = j + 1
        if i < n:
            if body[i] != ",":
                raise ParseError("expected ',' between labels", i)
            i += 1
    return name, make_labels(labels)


class SeriesRef:
    """Identity of one series."""

    __slots__ = ("id", "name", "labels", "key")

    def __init__(self, sid: int, name: str, labels: Labels) -> None:
        self.id = sid
        self.name = name
        self.labels = labels
        self.key = series_key(name, labels)

    def label(self, name: str) -> Optional[str]:
        if name == NAME_LABEL:
            return self.name
        for k, v in self.labels:
            if k == name:
                return v
        return None

    def as_dict(self, with_name: bool = True) -> Dict[str, str]:
        d = dict(self.labels)
        if with_name:
            d[NAME_LABEL] = self.name
        return d

    def __repr__(self) -> str:
        return f"SeriesRef({self.key})"


def parse_duration(text: str) -> int:
    """'90s', '5m', '1h30m', '2d', '500ms' -> milliseconds."""
    s = text.strip()
    if not s:
        raise ParseError("empty duration")
    units = {"ms": 1, "s": 1000, "m": 60_000, "h": 3_600_000, "d": 86_400_000, "w": 604_800_000}
    total = 0
    pos = 0
    for m in re.finditer(r"(\d+)(ms|s|m|h|d|w)", s):
        if m.start() != pos:
            raise ParseError(f"bad duration {text!r}")
        total += int(m.group(1)) * units[m.group(2)]
        pos = m.end()
    if pos != len(s) or total == 0 and not re.fullmatch(r"0+(ms|s|m|h|d|w)", s):
        raise ParseError(f"bad duration {text!r}")
    return total


def format_duration(ms: int) -> str:
    if ms == 0:
        return "0s"
    parts = []
    for unit, size in (("w", 604_800_000), ("d", 86_400_000), ("h", 3_600_000), ("m", 60_000), ("s", 1000), ("ms", 1)):
        if ms >= size:
            q, ms = divmod(ms, size)
            parts.append(f"{q}{unit}")
    return "".join(parts)


def sorted_points(points: Iterable[Point]) -> List[Point]:
    return sorted(points, key=lambda p: p[0])


def clamp_labels(labels: Sequence[Tuple[str, str]], keep: Sequence[str]) -> Labels:
    keepset = set(keep)
    return tuple((k, v) for k, v in labels if k in keepset)
