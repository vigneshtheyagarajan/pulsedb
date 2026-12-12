"""Parser for the line protocol used by the /write endpoint.

    measurement[,tag=value...] field=value[,field=value...] [timestamp]

    cpu,host=web1,dc=eu usage=0.64,idle=0.31 1700000000000
    requests,route=/a\\ b count=12i

The series name is the measurement for a field called `value`, otherwise `measurement_field`. Numbers may carry a
trailing `i` (integer); `t`/`true`/`f`/`false` become 1 and 0. Spaces, commas and equals signs inside names are
escaped with a backslash.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from .errors import ParseError
from .model import NAME_RE, make_labels, validate_name

Sample = Tuple[str, Dict[str, str], int, float]

PRECISION = {"ns": 1_000_000, "us": 1_000, "ms": 1, "s": 0.001}  # divisor to reach milliseconds


def _split_unescaped(s: str, sep: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    i = 0
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s):
            cur.append(c)
            cur.append(s[i + 1])
            i += 2
            continue
        if c == sep:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    parts.append("".join(cur))
    return parts


def _unescape(s: str) -> str:
    out: List[str] = []
    i = 0
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s) and s[i + 1] in " ,=\\":
            out.append(s[i + 1])
            i += 2
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _split_sections(line: str) -> List[str]:
    """Split on unescaped spaces, ignoring runs of them."""
    return [p for p in _split_unescaped(line, " ") if p != ""]


def _parse_value(text: str) -> float:
    t = text.strip()
    if t in ("t", "T", "true", "True", "TRUE"):
        return 1.0
    if t in ("f", "F", "false", "False", "FALSE"):
        return 0.0
    if t.endswith("i") and t[:-1].lstrip("+-").isdigit():
        return float(int(t[:-1]))
    try:
        v = float(t)
    except ValueError:
        raise ParseError(f"field value {text!r} is not a number")
    if math.isinf(v):
        raise ParseError("infinite values are not accepted")
    return v


def to_millis(raw: int, precision: str) -> int:
    if precision not in PRECISION:
        raise ParseError(f"unknown precision {precision!r}; use ns, us, ms or s")
    if precision == "s":
        return raw * 1000
    return raw // PRECISION[precision]  # type: ignore[operator]


def parse_line(line: str, precision: str = "ms", default_ts: Optional[int] = None) -> List[Sample]:
    """Parse one line into one sample per field."""
    sections = _split_sections(line.strip())
    if len(sections) < 2 or len(sections) > 3:
        raise ParseError("expected 'measurement[,tags] fields [timestamp]'")
    head = _split_unescaped(sections[0], ",")
    measurement = _unescape(head[0])
    validate_name(measurement)
    tags: Dict[str, str] = {}
    for item in head[1:]:
        kv = _split_unescaped(item, "=")
        if len(kv) != 2 or not kv[0]:
            raise ParseError(f"bad tag {item!r}")
        tags[_unescape(kv[0])] = _unescape(kv[1])
    make_labels(tags)  # validate

    if len(sections) == 3:
        try:
            ts = to_millis(int(sections[2]), precision)
        except ValueError:
            raise ParseError(f"bad timestamp {sections[2]!r}")
    elif default_ts is not None:
        ts = default_ts
    else:
        raise ParseError("missing timestamp")

    samples: List[Sample] = []
    for item in _split_unescaped(sections[1], ","):
        kv = _split_unescaped(item, "=")
        if len(kv) != 2 or not kv[0]:
            raise ParseError(f"bad field {item!r}")
        field = _unescape(kv[0])
        if not NAME_RE.match(field):
            raise ParseError(f"bad field name {field!r}")
        name = measurement if field == "value" else f"{measurement}_{field}"
        samples.append((name, dict(tags), ts, _parse_value(kv[1])))
    return samples


def parse_lines(
    text: str, precision: str = "ms", default_ts: Optional[int] = None
) -> Tuple[List[Sample], List[Tuple[int, str]]]:
    """Parse a whole body. Returns (samples, [(line_number, error message)]); bad lines do not stop the rest."""
    samples: List[Sample] = []
    errors: List[Tuple[int, str]] = []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            samples.extend(parse_line(line, precision, default_ts))
        except ParseError as exc:
            errors.append((n, str(exc)))
        except Exception as exc:  # InvalidName and friends
            errors.append((n, str(exc)))
    return samples, errors


def format_line(name: str, labels: Dict[str, str], ts: int, value: float) -> str:
    """Render one sample back into line protocol (the inverse of parse_line for a single field)."""

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace(" ", "\\ ").replace(",", "\\,").replace("=", "\\=")

    tags = "".join(f",{esc(k)}={esc(v)}" for k, v in sorted(labels.items()))
    return f"{esc(name)}{tags} value={value!r} {ts}"
