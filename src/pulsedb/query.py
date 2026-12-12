"""A small PromQL-style query language.

    avg_over_time(cpu{host=~"web.*"}[5m])
    sum(rate(requests_total[1m])) by (route)
    topk(3, max_over_time(latency[10m]))
    avg_over_time(cpu[5m]) > 0.9
    memory_used / memory_total * 100
"""
from __future__ import annotations

import bisect
import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

from . import functions as fn
from .errors import ParseError, QueryError
from .index import Matcher
from .model import NAME_LABEL, Point, format_duration, parse_duration
from .store import SelectedSeries, Store

LabelSet = Tuple[Tuple[str, str], ...]


# ---- AST ----------------------------------------------------------------------------------------


class Node:
    pass


class Number(Node):
    def __init__(self, value: float) -> None:
        self.value = value

    def __repr__(self) -> str:
        return repr(self.value)


class Selector(Node):
    def __init__(self, name: Optional[str], matchers: List[Matcher], range_ms: int = 0, offset_ms: int = 0) -> None:
        self.name = name
        self.matchers = matchers
        self.range_ms = range_ms
        self.offset_ms = offset_ms

    def __repr__(self) -> str:
        m = ",".join(repr(x) for x in self.matchers)
        s = (self.name or "") + (f"{{{m}}}" if m else "")
        if self.range_ms:
            s += f"[{format_duration(self.range_ms)}]"
        if self.offset_ms:
            s += f" offset {format_duration(self.offset_ms)}"
        return s


class Call(Node):
    def __init__(self, func: str, args: List[Node]) -> None:
        self.func = func
        self.args = args

    def __repr__(self) -> str:
        return f"{self.func}({', '.join(map(repr, self.args))})"


class Aggregate(Node):
    def __init__(self, op: str, param: Optional[Node], expr: Node, grouping: Tuple[str, ...], without: bool) -> None:
        self.op = op
        self.param = param
        self.expr = expr
        self.grouping = grouping
        self.without = without

    def __repr__(self) -> str:
        p = f"{self.param!r}, " if self.param is not None else ""
        g = f" {'without' if self.without else 'by'} ({', '.join(self.grouping)})" if self.grouping or self.without else ""
        return f"{self.op}({p}{self.expr!r}){g}"


class Binary(Node):
    def __init__(self, op: str, lhs: Node, rhs: Node) -> None:
        self.op = op
        self.lhs = lhs
        self.rhs = rhs

    def __repr__(self) -> str:
        return f"({self.lhs!r} {self.op} {self.rhs!r})"


class Neg(Node):
    def __init__(self, expr: Node) -> None:
        self.expr = expr

    def __repr__(self) -> str:
        return f"-{self.expr!r}"


# ---- lexer --------------------------------------------------------------------------------------


class Token:
    __slots__ = ("kind", "text", "pos")

    def __init__(self, kind: str, text: str, pos: int) -> None:
        self.kind = kind
        self.text = text
        self.pos = pos

    def __repr__(self) -> str:
        return f"{self.kind}:{self.text}"


TWO_CHAR = ("==", "!=", ">=", "<=", "=~", "!~")
ONE_CHAR = "+-*/%^()<>{}[],="


def lex(text: str) -> List[Token]:
    toks: List[Token] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
            continue
        if c == "#":  # comment to end of line
            while i < n and text[i] != "\n":
                i += 1
            continue
        if c.isdigit() or (c == "." and i + 1 < n and text[i + 1].isdigit()):
            j = i
            while j < n and (text[j].isdigit() or text[j] == "."):
                j += 1
            if j < n and text[j] in "eE":
                k = j + 1
                if k < n and text[k] in "+-":
                    k += 1
                if k < n and text[k].isdigit():
                    while k < n and text[k].isdigit():
                        k += 1
                    j = k
            toks.append(Token("number", text[i:j], i))
            i = j
            continue
        if c.isalpha() or c == "_":
            j = i
            while j < n and (text[j].isalnum() or text[j] in "_.:"):
                j += 1
            toks.append(Token("ident", text[i:j], i))
            i = j
            continue
        if c in "\"'":
            j = i + 1
            chars: List[str] = []
            while j < n and text[j] != c:
                if text[j] == "\\" and j + 1 < n:
                    j += 1
                    chars.append({"n": "\n", "t": "\t"}.get(text[j], text[j]))
                else:
                    chars.append(text[j])
                j += 1
            if j >= n:
                raise ParseError("unterminated string", i)
            toks.append(Token("string", "".join(chars), i))
            i = j + 1
            continue
        two = text[i : i + 2]
        if two in TWO_CHAR:
            toks.append(Token("op", two, i))
            i += 2
            continue
        if c in ONE_CHAR:
            toks.append(Token("op", c, i))
            i += 1
            continue
        raise ParseError(f"unexpected character {c!r}", i)
    toks.append(Token("eof", "", n))
    return toks


# ---- parser -------------------------------------------------------------------------------------

# functions taking a scalar next to the range selector: the value is the position of the *selector*
RANGE_FUNCS_WITH_PARAM = {"quantile_over_time": 1, "predict_linear": 0}


def _range_index(name: str) -> int:
    return RANGE_FUNCS_WITH_PARAM.get(name, 0)
MATH2 = {"clamp_min", "clamp_max"}
AGG_NAMES = set(fn.AGGREGATORS) | fn.PARAM_AGGREGATORS
COMPARISONS = ("==", "!=", ">=", "<=", ">", "<")
PRECEDENCE = {
    "^": 6,
    "*": 5, "/": 5, "%": 5,
    "+": 4, "-": 4,
    "==": 3, "!=": 3, ">=": 3, "<=": 3, ">": 3, "<": 3,
}
SCALAR_FUNCS = {"time"}
OTHER_FUNCS = {"absent", "scalar", "vector"}


class Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.toks = lex(text)
        self.i = 0

    @property
    def tok(self) -> Token:
        return self.toks[self.i]

    def advance(self) -> Token:
        t = self.toks[self.i]
        self.i += 1
        return t

    def accept(self, kind: str, text: Optional[str] = None) -> Optional[Token]:
        t = self.tok
        if t.kind == kind and (text is None or t.text == text):
            return self.advance()
        return None

    def expect(self, kind: str, text: Optional[str] = None) -> Token:
        t = self.accept(kind, text)
        if t is None:
            want = text or kind
            raise ParseError(f"expected {want!r} but found {self.tok.text or 'end of query'!r}", self.tok.pos)
        return t

    def parse(self) -> Node:
        if self.tok.kind == "eof":
            raise ParseError("empty query")
        node = self.expr(0)
        if self.tok.kind != "eof":
            raise ParseError(f"unexpected {self.tok.text!r}", self.tok.pos)
        return node

    def expr(self, min_prec: int) -> Node:
        lhs = self.unary()
        while self.tok.kind == "op" and self.tok.text in PRECEDENCE and PRECEDENCE[self.tok.text] >= min_prec:
            op = self.advance().text
            prec = PRECEDENCE[op]
            # ^ is right associative, the rest are left associative
            rhs = self.expr(prec if op == "^" else prec + 1)
            lhs = Binary(op, lhs, rhs)
        return lhs

    def unary(self) -> Node:
        if self.accept("op", "-"):
            inner = self.unary()
            return Number(-inner.value) if isinstance(inner, Number) else Neg(inner)
        if self.accept("op", "+"):
            return self.unary()
        return self.primary()

    def primary(self) -> Node:
        t = self.tok
        if t.kind == "number":
            self.advance()
            return Number(float(t.text))
        if self.accept("op", "("):
            e = self.expr(0)
            self.expect("op", ")")
            return e
        if t.kind == "op" and t.text == "{":
            return self.selector(None)
        if t.kind == "ident":
            name = self.advance().text
            if self.tok.kind == "op" and self.tok.text == "(":
                return self.call(name, t.pos)
            if name in AGG_NAMES and self.tok.kind == "ident" and self.tok.text in ("by", "without"):
                return self.call(name, t.pos)
            return self.selector(name)
        raise ParseError(f"unexpected {t.text or 'end of query'!r}", t.pos)

    def selector(self, name: Optional[str]) -> Selector:
        matchers: List[Matcher] = []
        if self.accept("op", "{"):
            while not self.accept("op", "}"):
                label = self.expect("ident").text
                if self.tok.kind != "op" or self.tok.text not in ("=", "!=", "=~", "!~"):
                    raise ParseError("expected a matcher operator (=, !=, =~, !~)", self.tok.pos)
                op = self.advance().text
                value = self.expect("string").text
                matchers.append(Matcher(label, op, value))
                if not self.accept("op", ","):
                    self.expect("op", "}")
                    break
        if name is None and not matchers:
            raise ParseError("a selector needs a metric name or at least one matcher", self.tok.pos)
        range_ms = 0
        if self.accept("op", "["):
            # the duration is lexed as a number followed by an identifier, e.g. 5 m -> read the raw text instead
            start = self.toks[self.i - 1].pos + 1
            end = self.text.find("]", start)
            if end < 0:
                raise ParseError("unterminated range", start)
            range_ms = parse_duration(self.text[start:end])
            while self.tok.kind != "eof" and self.tok.pos <= end:
                self.i += 1
        offset_ms = 0
        if self.tok.kind == "ident" and self.tok.text == "offset":
            self.advance()
            start = self.tok.pos
            j = start
            while j < len(self.text) and (self.text[j].isalnum()):
                j += 1
            offset_ms = parse_duration(self.text[start:j])
            while self.tok.kind != "eof" and self.tok.pos < j:
                self.i += 1
        return Selector(name, matchers, range_ms, offset_ms)

    def grouping(self) -> Tuple[Tuple[str, ...], bool, bool]:
        if self.tok.kind == "ident" and self.tok.text in ("by", "without"):
            without = self.advance().text == "without"
            self.expect("op", "(")
            labels: List[str] = []
            while not self.accept("op", ")"):
                labels.append(self.expect("ident").text)
                if not self.accept("op", ","):
                    self.expect("op", ")")
                    break
            return tuple(labels), without, True
        return (), False, False

    def call(self, name: str, pos: int) -> Node:
        grouping, without, had = self.grouping()  # sum by (x) (expr)
        self.expect("op", "(")
        args: List[Node] = []
        while not self.accept("op", ")"):
            args.append(self.expr(0))
            if not self.accept("op", ","):
                self.expect("op", ")")
                break
        if name in AGG_NAMES:
            if not had:
                grouping, without, had = self.grouping()
            param: Optional[Node] = None
            if name in fn.PARAM_AGGREGATORS:
                if len(args) != 2:
                    raise ParseError(f"{name} takes a parameter and an expression", pos)
                param, expr = args
            else:
                if len(args) != 1:
                    raise ParseError(f"{name} takes one expression", pos)
                expr = args[0]
            return Aggregate(name, param, expr, grouping, without)
        self._check_call(name, args, pos)
        return Call(name, args)

    def _check_call(self, name: str, args: List[Node], pos: int) -> None:
        want: Optional[int] = None
        if name in fn.RANGE_FUNCS:
            want = 1
        elif name in RANGE_FUNCS_WITH_PARAM:
            want = 2
        elif name in fn.MATH_FUNCS:
            want = 1
        elif name in MATH2:
            want = 2
        elif name == "clamp":
            want = 3
        elif name in SCALAR_FUNCS:
            want = 0
        elif name in OTHER_FUNCS:
            want = 1
        else:
            raise ParseError(f"unknown function {name!r}", pos)
        if len(args) != want:
            raise ParseError(f"{name} takes {want} argument(s), got {len(args)}", pos)
        if name in fn.RANGE_FUNCS or name in RANGE_FUNCS_WITH_PARAM:
            sel = args[_range_index(name)]
            if not isinstance(sel, Selector) or not sel.range_ms:
                raise ParseError(f"{name} needs a range selector such as metric[5m]", pos)


def parse(text: str) -> Node:
    return Parser(text).parse()


# ---- evaluation ---------------------------------------------------------------------------------


class Sample:
    __slots__ = ("labels", "value")

    def __init__(self, labels: LabelSet, value: float) -> None:
        self.labels = labels
        self.value = value

    def __repr__(self) -> str:
        return f"Sample({dict(self.labels)}, {self.value})"

    def get(self, name: str) -> Optional[str]:
        for k, v in self.labels:
            if k == name:
                return v
        return None


Value = Union[float, List[Sample]]


def _drop_name(labels: LabelSet) -> LabelSet:
    return tuple((k, v) for k, v in labels if k != NAME_LABEL)


class Evaluator:
    """Evaluates an AST against a store. For range queries a single fetch per selector is cached."""

    def __init__(self, store: Store, lookback_ms: int = 300_000, span: Optional[Tuple[int, int]] = None) -> None:
        self.store = store
        self.lookback = lookback_ms
        self.span = span
        self._cache: Dict[int, List[SelectedSeries]] = {}
        self._ts_cache: Dict[int, List[List[int]]] = {}

    # -- selectors ----

    def _series_for(self, sel: Selector, lo: int, hi: int) -> List[SelectedSeries]:
        if self.span is not None:
            key = id(sel)
            if key not in self._cache:
                shift = sel.offset_ms
                reach = max(sel.range_ms, self.lookback)
                self._cache[key] = self.store.select(sel.name, sel.matchers, self.span[0] - reach - shift, self.span[1] - shift)
                self._ts_cache[key] = [[p[0] for p in s.points] for s in self._cache[key]]
            return self._cache[key]
        return self.store.select(sel.name, sel.matchers, lo, hi)

    def _window(self, sel: Selector, s: SelectedSeries, idx: int, lo: int, hi: int) -> List[Point]:
        """Points with lo < ts <= hi."""
        if self.span is not None:
            ts = self._ts_cache[id(sel)][idx]
            a = bisect.bisect_right(ts, lo)
            b = bisect.bisect_right(ts, hi)
            return s.points[a:b]
        return [p for p in s.points if lo < p[0] <= hi]

    def _labels(self, ref_labels: Dict[str, str]) -> LabelSet:
        return tuple(sorted(ref_labels.items()))

    # -- entry ----

    def eval(self, node: Node, t: int) -> Value:
        if isinstance(node, Number):
            return node.value
        if isinstance(node, Selector):
            if node.range_ms:
                raise QueryError("a range selector must be passed to a function such as rate() or avg_over_time()")
            return self._instant(node, t)
        if isinstance(node, Neg):
            v = self.eval(node.expr, t)
            if isinstance(v, float):
                return -v
            return [Sample(_drop_name(s.labels), -s.value) for s in v]
        if isinstance(node, Call):
            return self._call(node, t)
        if isinstance(node, Aggregate):
            return self._aggregate(node, t)
        if isinstance(node, Binary):
            return self._binary(node, t)
        raise QueryError(f"cannot evaluate {node!r}")

    def _instant(self, sel: Selector, t: int) -> List[Sample]:
        at = t - sel.offset_ms
        out: List[Sample] = []
        if self.span is not None:
            for i, s in enumerate(self._series_for(sel, at - self.lookback, at)):
                pts = self._window(sel, s, i, at - self.lookback, at)
                if pts:
                    out.append(Sample(self._labels(s.ref.as_dict()), pts[-1][1]))
            return out
        for ref, (pt, v) in self.store.instant(sel.name, sel.matchers, at, self.lookback):
            out.append(Sample(self._labels(ref.as_dict()), v))
        return out

    # -- functions ----

    def _call(self, node: Call, t: int) -> Value:
        name = node.func
        if name in fn.RANGE_FUNCS or name in RANGE_FUNCS_WITH_PARAM:
            sel = node.args[_range_index(name)]
            assert isinstance(sel, Selector)
            extra: Optional[float] = None
            if name in RANGE_FUNCS_WITH_PARAM:
                extra = self._scalar(node.args[1 - _range_index(name)], t, name)
            return self._range_call(name, sel, extra, t)
        if name in fn.MATH_FUNCS:
            return self._map(node.args[0], t, fn.MATH_FUNCS[name], name)
        if name in MATH2:
            bound = self._scalar(node.args[1], t, name)
            f = (lambda v: max(v, bound)) if name == "clamp_min" else (lambda v: min(v, bound))
            return self._map(node.args[0], t, f, name)
        if name == "clamp":
            lo = self._scalar(node.args[1], t, name)
            hi = self._scalar(node.args[2], t, name)
            return self._map(node.args[0], t, lambda v: min(max(v, lo), hi), name)
        if name == "time":
            return t / 1000.0
        if name == "absent":
            v = self.eval(node.args[0], t)
            if isinstance(v, float):
                return []
            if v:
                return []
            sel = node.args[0]
            labels: List[Tuple[str, str]] = []
            if isinstance(sel, Selector):
                labels = [(m.label, m.value) for m in sel.matchers if m.op == "="]
            return [Sample(tuple(sorted(labels)), 1.0)]
        if name == "scalar":
            v = self.eval(node.args[0], t)
            if isinstance(v, float):
                return v
            return v[0].value if len(v) == 1 else math.nan
        if name == "vector":
            v = self.eval(node.args[0], t)
            if isinstance(v, float):
                return [Sample((), v)]
            return v
        raise QueryError(f"unknown function {name}")

    def _scalar(self, node: Node, t: int, fname: str) -> float:
        v = self.eval(node, t)
        if not isinstance(v, float):
            raise QueryError(f"{fname}: expected a number argument")
        return v

    def _range_call(self, name: str, sel: Selector, extra: Optional[float], t: int) -> List[Sample]:
        hi = t - sel.offset_ms
        lo = hi - sel.range_ms
        out: List[Sample] = []
        for i, s in enumerate(self._series_for(sel, lo + 1, hi)):
            pts = self._window(sel, s, i, lo, hi)
            if not pts:
                continue
            if name == "quantile_over_time":
                val = fn.quantile_over_time(extra, pts)  # type: ignore[arg-type]
            elif name == "predict_linear":
                val = fn.predict_linear(pts, extra)  # type: ignore[arg-type]
            else:
                val = fn.RANGE_FUNCS[name](pts)
            if val is None or math.isnan(val):
                continue
            out.append(Sample(_drop_name(self._labels(s.ref.as_dict())), val))
        return out

    def _map(self, arg: Node, t: int, f, fname: str) -> Value:
        v = self.eval(arg, t)
        if isinstance(v, float):
            return f(v)
        out = []
        for s in v:
            r = f(s.value)
            if not math.isnan(r):
                out.append(Sample(_drop_name(s.labels), r))
        return out

    # -- aggregation ----

    def _aggregate(self, node: Aggregate, t: int) -> List[Sample]:
        v = self.eval(node.expr, t)
        if isinstance(v, float):
            raise QueryError(f"{node.op}: expected a vector, got a number")
        param: Optional[float] = None
        if node.param is not None:
            param = self._scalar(node.param, t, node.op)
        groups: Dict[LabelSet, List[Sample]] = {}
        for s in v:
            key = self._group_key(s.labels, node)
            groups.setdefault(key, []).append(s)
        out: List[Sample] = []
        for key in sorted(groups):
            members = groups[key]
            if node.op in ("topk", "bottomk"):
                k = int(param or 0)
                ordered = sorted(members, key=lambda s: (s.value, s.labels), reverse=(node.op == "topk"))
                out.extend(Sample(s.labels, s.value) for s in ordered[: max(k, 0)])
                continue
            vals = [s.value for s in members]
            if node.op == "quantile":
                q = fn.quantile(param if param is not None else 0.5, vals)
                if q is not None:
                    out.append(Sample(key, q))
            else:
                out.append(Sample(key, fn.AGGREGATORS[node.op](vals)))
        return out

    @staticmethod
    def _group_key(labels: LabelSet, node: Aggregate) -> LabelSet:
        if node.without:
            drop = set(node.grouping) | {NAME_LABEL}
            return tuple((k, v) for k, v in labels if k not in drop)
        keep = set(node.grouping)
        return tuple((k, v) for k, v in labels if k in keep)

    # -- binary operators ----

    def _binary(self, node: Binary, t: int) -> Value:
        a = self.eval(node.lhs, t)
        b = self.eval(node.rhs, t)
        op = node.op
        is_cmp = op in COMPARISONS
        if isinstance(a, float) and isinstance(b, float):
            if is_cmp:
                return 1.0 if fn.compare(op, a, b) else 0.0
            return fn.arith(op, a, b)
        if isinstance(a, float):
            return self._vec_scalar(b, a, op, scalar_left=True)
        if isinstance(b, float):
            return self._vec_scalar(a, b, op, scalar_left=False)
        return self._vec_vec(a, b, op)

    @staticmethod
    def _vec_scalar(vec: List[Sample], scalar: float, op: str, scalar_left: bool) -> List[Sample]:
        out: List[Sample] = []
        for s in vec:
            x, y = (scalar, s.value) if scalar_left else (s.value, scalar)
            if op in COMPARISONS:
                if fn.compare(op, x, y):
                    out.append(Sample(s.labels, s.value))  # a filter: keep the original value
                continue
            r = fn.arith(op, x, y)
            if not math.isnan(r):
                out.append(Sample(_drop_name(s.labels), r))
        return out

    @staticmethod
    def _vec_vec(a: List[Sample], b: List[Sample], op: str) -> List[Sample]:
        right: Dict[LabelSet, Sample] = {}
        for s in b:
            right[_drop_name(s.labels)] = s
        out: List[Sample] = []
        for s in a:
            key = _drop_name(s.labels)
            other = right.get(key)
            if other is None:
                continue
            if op in COMPARISONS:
                if fn.compare(op, s.value, other.value):
                    out.append(Sample(s.labels, s.value))
                continue
            r = fn.arith(op, s.value, other.value)
            if not math.isnan(r):
                out.append(Sample(key, r))
        return out


# ---- results ------------------------------------------------------------------------------------


class RangeSeries:
    __slots__ = ("labels", "points")

    def __init__(self, labels: LabelSet, points: List[Point]) -> None:
        self.labels = labels
        self.points = points

    def as_dict(self) -> dict:
        return {"labels": dict(self.labels), "points": [[t, v] for t, v in self.points]}


class Engine:
    """Parses and runs queries against a store."""

    MAX_STEPS = 20_000

    def __init__(self, store: Store, lookback_ms: int = 300_000) -> None:
        self.store = store
        self.lookback = lookback_ms

    def instant(self, query: Union[str, Node], t: int) -> Value:
        ast = parse(query) if isinstance(query, str) else query
        v = Evaluator(self.store, self.lookback).eval(ast, t)
        if isinstance(v, list):
            v = sorted(v, key=lambda s: s.labels)
        return v

    def range(self, query: Union[str, Node], start: int, end: int, step: int) -> List[RangeSeries]:
        if step <= 0:
            raise QueryError("step must be positive")
        if end < start:
            raise QueryError("end must not be before start")
        n = (end - start) // step + 1
        if n > self.MAX_STEPS:
            raise QueryError(f"too many steps ({n} > {self.MAX_STEPS}); use a larger step")
        ast = parse(query) if isinstance(query, str) else query
        ev = Evaluator(self.store, self.lookback, span=(start, end))
        acc: Dict[LabelSet, List[Point]] = {}
        t = start
        while t <= end:
            v = ev.eval(ast, t)
            if isinstance(v, float):
                if not math.isnan(v):
                    acc.setdefault((), []).append((t, v))
            else:
                for s in v:
                    acc.setdefault(s.labels, []).append((t, s.value))
            t += step
        return [RangeSeries(k, acc[k]) for k in sorted(acc)]


def result_to_json(v: Value) -> dict:
    if isinstance(v, float):
        return {"type": "scalar", "value": v}
    return {"type": "vector", "samples": [{"labels": dict(s.labels), "value": s.value} for s in v]}
