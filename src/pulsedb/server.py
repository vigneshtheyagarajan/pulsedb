from __future__ import annotations

import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Optional, Tuple

from .alerts import Rule
from .errors import MethodNotAllowed, NotFound, ParseError, PulseError
from .query import Selector, parse, result_to_json
from .rollup import RollupRule
from .service import Service

MAX_BODY = 8 * 1024 * 1024


class ApiResult:
    def __init__(self, status: int, body: Any = None, content_type: str = "application/json") -> None:
        self.status = status
        self.body = body
        self.content_type = content_type


def _int_param(q: Dict[str, str], name: str, default: Optional[int] = None) -> int:
    raw = q.get(name)
    if raw is None or raw == "":
        if default is None:
            raise PulseError(f"missing parameter {name!r}", "missing_parameter")
        return default
    try:
        return int(raw)
    except ValueError:
        raise PulseError(f"parameter {name!r} must be an integer", "bad_parameter")


class Api:
    """The HTTP surface as plain functions, so it can be tested without a socket."""

    def __init__(self, service: Service, token: Optional[str] = None) -> None:
        self.svc = service
        self.token = token

    def handle(self, method: str, url: str, body: bytes = b"", headers: Optional[Dict[str, str]] = None) -> ApiResult:
        headers = {k.lower(): v for k, v in (headers or {}).items()}
        parts = urllib.parse.urlsplit(url)
        path = parts.path.rstrip("/") or "/"
        q = {k: v[-1] for k, v in urllib.parse.parse_qs(parts.query, keep_blank_values=True).items()}
        try:
            if path == "/healthz":
                return ApiResult(200, {"status": "ok"})
            if self.token and headers.get("authorization") != f"Bearer {self.token}":
                return ApiResult(401, {"error": {"code": "unauthorized", "message": "missing or invalid bearer token"}})
            return self._route(method.upper(), path, q, body)
        except PulseError as exc:
            return ApiResult(exc.status, {"error": {"code": exc.code, "message": str(exc)}})
        except Exception:
            return ApiResult(500, {"error": {"code": "internal", "message": "internal error"}})

    # ---- routing ----

    def _route(self, method: str, path: str, q: Dict[str, str], body: bytes) -> ApiResult:
        svc = self.svc
        if path == "/write":
            self._need(method, "POST")
            res, errors = svc.write_lines(body.decode("utf-8", "replace"), q.get("precision", "ms"))
            out = {"accepted": res.accepted, "replaced": res.replaced, "rejected": res.rejected, "errors": [{"line": n, "error": m} for n, m in errors[:10]], "error_count": len(errors)}
            if errors and res.accepted == 0 and res.replaced == 0:
                return ApiResult(400, out)
            return ApiResult(200, out)
        if path == "/query":
            self._need(method, "GET")
            query = self._query(q)
            t = svc.parse_time(q.get("time"))
            return ApiResult(200, {"status": "success", "time": t, "data": result_to_json(svc.engine.instant(query, t))})
        if path == "/query_range":
            self._need(method, "GET")
            query = self._query(q)
            end = svc.parse_time(q.get("end"))
            start = svc.parse_time(q.get("start"), end - 3_600_000)
            step = svc.parse_step(q.get("step", "15s"))
            series = svc.engine.range(query, start, end, step)
            return ApiResult(200, {"status": "success", "start": start, "end": end, "step": step, "data": [s.as_dict() for s in series]})
        if path == "/series":
            self._need(method, "GET")
            sel = self._selector(q.get("match", ""))
            refs = svc.store.series_refs(sel.name, sel.matchers)
            limit = _int_param(q, "limit", 1000)
            return ApiResult(200, {"total": len(refs), "series": [r.as_dict() for r in refs[:limit]]})
        if path == "/metrics":
            self._need(method, "GET")
            return ApiResult(200, {"metrics": svc.store.metric_names()})
        if path == "/labels":
            self._need(method, "GET")
            return ApiResult(200, {"labels": svc.store.label_names()})
        if path.startswith("/label/") and path.endswith("/values"):
            self._need(method, "GET")
            label = urllib.parse.unquote(path[len("/label/") : -len("/values")])
            return ApiResult(200, {"label": label, "values": svc.store.label_values(label)})
        if path == "/status":
            self._need(method, "GET")
            return ApiResult(200, svc.status())
        if path == "/rules":
            if method == "GET":
                return ApiResult(200, {"rules": [r.to_dict() for r in svc.alerts.rules()]})
            self._need(method, "POST")
            rule = Rule.from_dict(self._json(body))
            svc.alerts.add_rule(rule)
            return ApiResult(201, rule.to_dict())
        if path.startswith("/rules/"):
            self._need(method, "DELETE")
            svc.alerts.remove_rule(urllib.parse.unquote(path[len("/rules/") :]))
            return ApiResult(200, {"deleted": True})
        if path == "/alerts":
            self._need(method, "GET")
            return ApiResult(200, {"alerts": [a.to_dict() for a in svc.alerts.active()], "history": svc.alerts.history(_int_param(q, "history", 20))})
        if path == "/silences":
            if method == "GET":
                return ApiResult(200, {"silences": [s.to_dict() for s in svc.alerts.silences(svc.clock())]})
            self._need(method, "POST")
            d = self._json(body)
            from .index import Matcher

            ms = []
            for m in d.get("matchers", []):
                if not isinstance(m, dict):
                    raise PulseError("matchers must be objects like {label, op, value}", "invalid_silence")
                ms.append(Matcher(str(m.get("label")), str(m.get("op", "=")), str(m.get("value", ""))))
            starts = int(d.get("starts", svc.clock()))
            ends = int(d["ends"]) if "ends" in d else starts + int(d.get("duration_ms", 3_600_000))
            s = svc.alerts.add_silence(ms, starts, ends, str(d.get("comment", "")))
            return ApiResult(201, s.to_dict())
        if path.startswith("/silences/"):
            self._need(method, "DELETE")
            try:
                sid = int(path[len("/silences/") :])
            except ValueError:
                raise NotFound("no such silence")
            svc.alerts.remove_silence(sid)
            return ApiResult(200, {"deleted": True})
        if path == "/snapshot":
            self._need(method, "POST")
            if not svc.durable:
                raise PulseError("the server was started without a data directory", "not_durable")
            return ApiResult(200, {"points": svc.durable.snapshot()})
        raise NotFound("no such route")

    @staticmethod
    def _need(method: str, want: str) -> None:
        if method != want:
            raise MethodNotAllowed(f"use {want}")

    @staticmethod
    def _json(body: bytes) -> dict:
        try:
            d = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise PulseError("request body is not valid JSON", "bad_json")
        if not isinstance(d, dict):
            raise PulseError("request body must be a JSON object", "bad_json")
        return d

    @staticmethod
    def _query(q: Dict[str, str]) -> str:
        text = q.get("query", "")
        if not text:
            raise PulseError("missing parameter 'query'", "missing_parameter")
        return text

    @staticmethod
    def _selector(text: str) -> Selector:
        if not text:
            return Selector(None, [])
        node = parse(text)
        if not isinstance(node, Selector) or node.range_ms:
            raise ParseError("match must be a plain selector such as cpu{host=\"a\"}")
        return node


class Handler(BaseHTTPRequestHandler):
    api: Api
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # silence the default stderr logging
        pass

    def _serve(self) -> None:
        length = int(self.headers.get("content-length") or 0)
        if length > MAX_BODY:
            self._send(ApiResult(413, {"error": {"code": "body_too_large", "message": f"body larger than {MAX_BODY} bytes"}}))
            self.close_connection = True
            return
        body = self.rfile.read(length) if length else b""
        res = self.api.handle(self.command, self.path, body, dict(self.headers.items()))
        self._send(res)

    def _send(self, res: ApiResult) -> None:
        data = json.dumps(res.body, separators=(",", ":")).encode("utf-8") if res.body is not None else b""
        self.send_response(res.status)
        self.send_header("content-type", res.content_type)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = do_DELETE = do_PUT = _serve


class PulseServer:
    """The HTTP server plus a background thread that calls Service.tick every `tick_ms`."""

    def __init__(self, service: Service, host: str = "127.0.0.1", port: int = 0, token: Optional[str] = None, tick_ms: int = 1000) -> None:
        self.service = service
        self.api = Api(service, token)
        handler = type("BoundHandler", (Handler,), {"api": self.api})
        self.httpd = ThreadingHTTPServer((host, port), handler)
        self.httpd.daemon_threads = True
        self.tick_ms = tick_ms
        self._stop = threading.Event()
        self._threads: list = []
        self.tick_errors = 0

    @property
    def port(self) -> int:
        return self.httpd.server_address[1]

    def start(self) -> "PulseServer":
        t = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        self._threads.append(t)
        if self.tick_ms > 0:
            tt = threading.Thread(target=self._ticker, daemon=True)
            tt.start()
            self._threads.append(tt)
        return self

    def _ticker(self) -> None:
        while not self._stop.wait(self.tick_ms / 1000.0):
            try:
                self.service.tick()
            except Exception:
                self.tick_errors += 1

    def stop(self) -> None:
        self._stop.set()
        self.httpd.shutdown()
        self.httpd.server_close()
        for t in self._threads:
            t.join(2)
        self.service.close()
