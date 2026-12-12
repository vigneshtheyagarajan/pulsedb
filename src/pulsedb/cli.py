from __future__ import annotations

import argparse
import json
import sys
import time
from typing import List, Optional

from .errors import PulseError
from .model import parse_duration
from .server import PulseServer
from .service import Service
from .simulator import Simulator


def _duration(text: str) -> int:
    return int(text) if text.isdigit() else parse_duration(text)


def cmd_serve(args: argparse.Namespace) -> int:
    svc = Service(retention_ms=_duration(args.retention) if args.retention else 0, data_dir=args.data,
                  snapshot_every_ms=_duration(args.snapshot_every) if args.snapshot_every else 0)
    if svc.durable:
        print(f"recovered {svc.durable.recovered} log records (snapshot at {svc.durable.snapshot_n})")
    server = PulseServer(svc, args.host, args.port, args.token, tick_ms=1000).start()
    print(f"pulsedb listening on http://{args.host}:{server.port}")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    sim = Simulator(args.hosts, args.seed)
    svc = Service(data_dir=args.data, clock=lambda: sim.ts)
    n = 0
    for name, labels, ts, v in sim.run(args.ticks):
        svc.store.write(name, labels, ts, v, strict=False)
        n += 1
    st = svc.status()
    print(f"wrote {n} samples; {st['series']} series, compression {st['compression_ratio']}x")
    if args.query:
        for q in args.query:
            res = svc.engine.instant(q, sim.ts)
            print(f"{q} =>")
            if isinstance(res, float):
                print(f"  {res}")
            else:
                for s in res[: args.limit]:
                    print(f"  {dict(s.labels)} {s.value:.4g}")
    svc.close()
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    svc = Service(data_dir=args.data)
    try:
        t = svc.parse_time(args.time) if args.time else (svc.store.last_timestamp() or svc.clock())
        res = svc.engine.instant(args.expr, t)
    except PulseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        svc.close()
    if isinstance(res, float):
        print(res)
    else:
        for s in res:
            print(f"{dict(s.labels)} {s.value:.6g}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    sim = Simulator(args.hosts, 1)
    samples = list(sim.run(args.ticks))
    svc = Service(clock=lambda: sim.ts)
    t0 = time.perf_counter()
    for name, labels, ts, v in samples:
        svc.store.write(name, labels, ts, v, strict=False)
    dt = time.perf_counter() - t0
    print(f"{len(samples)} writes in {dt:.2f}s = {len(samples) / dt:,.0f} writes/s")
    t0 = time.perf_counter()
    for _ in range(20):
        svc.engine.instant("sum(rate(requests_total[5m])) by (dc)", sim.ts)
    print(f"query: {(time.perf_counter() - t0) / 20 * 1000:.1f} ms avg over 20 runs")
    print(f"compression: {svc.store.compression_ratio():.1f}x on sealed chunks")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="pulsedb", description="in-memory time-series database")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the HTTP server")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=9090)
    s.add_argument("--data", help="directory for the log and snapshots")
    s.add_argument("--retention", help="e.g. 24h")
    s.add_argument("--snapshot-every", help="e.g. 10m")
    s.add_argument("--token", help="require this bearer token")
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("simulate", help="generate sample metrics and run queries on them")
    s.add_argument("--hosts", type=int, default=10)
    s.add_argument("--ticks", type=int, default=360)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--data")
    s.add_argument("--query", action="append")
    s.add_argument("--limit", type=int, default=10)
    s.set_defaults(fn=cmd_simulate)

    s = sub.add_parser("query", help="run a query against a data directory")
    s.add_argument("--data", required=True)
    s.add_argument("--time")
    s.add_argument("expr")
    s.set_defaults(fn=cmd_query)

    s = sub.add_parser("bench", help="measure write and query speed")
    s.add_argument("--hosts", type=int, default=20)
    s.add_argument("--ticks", type=int, default=500)
    s.set_defaults(fn=cmd_bench)

    args = p.parse_args(argv)
    return args.fn(args)
