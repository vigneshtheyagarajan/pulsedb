# pulsedb

An in-memory **time-series database** written in pure Python (standard library only). It ingests metrics over HTTP,
stores them with Gorilla-style compression, answers PromQL-style queries, evaluates alert rules with silences, rolls
data up into coarser series, and survives crashes with a checksummed write-ahead log.

```
$ pulsedb simulate --hosts 10 --ticks 360 --query 'avg(cpu_usage) by (dc)'
wrote 14400 samples; 40 series, compression 2.3x
avg(cpu_usage) by (dc) =>
  {'dc': 'eu'} 0.3354
  {'dc': 'us'} 0.3051
```

## Why it exists

Monitoring is a real-time problem: samples arrive every few seconds from many machines, and the questions people ask
("is CPU above 90% for five minutes?", "which route got slower?") must be answered while the data is still arriving.
pulsedb is a small, readable implementation of the pieces such a system needs, with tests for every one of them.

## Features

| Area | What it does |
| --- | --- |
| Storage | Per-series head buffer plus sealed chunks; timestamps use delta-of-delta, values use XOR with leading/trailing-zero windows (the Gorilla scheme) |
| Index | Inverted index over `name` and labels; matchers `=`, `!=`, `=~`, `!~` (anchored regexes) |
| Queries | PromQL-style: selectors, ranges, `offset`, `rate`/`increase`/`irate`/`deriv`/`predict_linear`, `*_over_time`, aggregations with `by`/`without`, `topk`/`bottomk`/`quantile`, arithmetic, comparison filters, `absent`, math functions |
| Range queries | One fetch per selector, then evaluated at every step with binary search into the fetched points |
| Alerts | Rules with `for` durations (pending → firing → resolved), repeat notifications, silences, notification history |
| Rollups | Downsample into fixed buckets (`avg sum min max count last first`), resumable and idempotent |
| Durability | Write-ahead log with sequence numbers and CRC32; torn final record is dropped, damage elsewhere is an error; atomic snapshots; replay skips what a snapshot already holds |
| Ingest | Influx-style line protocol (`cpu,host=a user=0.3,system=0.1 1700000000000`), per-line error reporting, `ns/us/ms/s` precision |
| Guards | Series cardinality limit, body size limit, optional bearer token, retention |
| Sketch | DDSketch with relative-error quantiles, mergeable and serialisable |

## Quick start

Python 3.9 or newer, no dependencies.

```bash
pip install -e '.[dev]'
pytest
pulsedb serve --port 9090 --data ./data --retention 24h --snapshot-every 10m
```

Write and query:

```bash
curl -X POST localhost:9090/write --data-binary $'cpu,host=web1 value=0.64\ncpu,host=web2 value=0.91'
curl 'localhost:9090/query?query=avg(cpu)'
curl 'localhost:9090/query_range?query=sum(rate(requests_total[1m]))&start=-1h&step=30s'
```

Define an alert and a silence:

```bash
curl -X POST localhost:9090/rules -d '{"name":"HighCpu","expr":"avg_over_time(cpu[5m]) > 0.9","for":"2m","labels":{"severity":"page"}}'
curl -X POST localhost:9090/silences -d '{"matchers":[{"label":"host","op":"=","value":"web2"}],"duration_ms":3600000}'
curl localhost:9090/alerts
```

## HTTP API

| Method and path | Purpose |
| --- | --- |
| `POST /write?precision=ms` | Line protocol body; missing timestamps use the server clock |
| `GET /query?query=&time=` | Instant query. `time` is epoch ms, `-5m`, or `now` |
| `GET /query_range?query=&start=&end=&step=` | Range query (at most 20 000 steps) |
| `GET /series?match=&limit=` | Series matching a selector |
| `GET /metrics`, `/labels`, `/label/<name>/values` | Metadata |
| `GET /status` | Counters, compression ratio, uptime |
| `GET POST /rules`, `DELETE /rules/<name>` | Alert rules |
| `GET /alerts` | Active alerts and recent notifications |
| `GET POST /silences`, `DELETE /silences/<id>` | Silences |
| `POST /snapshot` | Force a snapshot (needs `--data`) |
| `GET /healthz` | Liveness, never needs a token |

Errors are JSON: `{"error": {"code": "parse_error", "message": "..."}}` with a matching HTTP status.

## Query language

```
rate(requests_total{route=~"/api/.*"}[5m])
sum(rate(requests_total[1m])) by (route)
topk(3, avg_over_time(latency_ms[10m]))
memory_used_gb / memory_total_gb * 100
avg_over_time(cpu_usage[5m]) > 0.9
predict_linear(disk_free[1h], 4 * 3600) < 0
absent(up{job="db"})
```

Vector-to-vector operators match series on their labels (minus `__name__`). A comparison keeps the left value of
every series that passes, so `cpu > 0.9` reads as a filter and can be used directly as an alert expression.

## Layout

```
src/pulsedb/
  encoding.py   bit writer/reader, Gorilla timestamp and value compression
  series.py     head buffer + sealed chunks for one series
  index.py      inverted index and label matchers
  store.py      thread-safe store: write, select, retention, listeners
  functions.py  range functions, aggregators, math
  query.py      lexer, parser, evaluator, instant and range engine
  alerts.py     rules, pending/firing/resolved state machine, silences
  rollup.py     downsampling rules
  durable.py    write-ahead log and snapshots
  lineproto.py  line protocol parser
  service.py    wires everything together; tick() does periodic work
  server.py     HTTP API and background ticker
  simulator.py  deterministic fleet metrics for demos and tests
  cli.py        serve | simulate | query | bench
docs/design.md  design notes and trade-offs
tests/          444 tests, including randomised comparisons against simple models
```

## Tests

```bash
pytest -q
```

The suite covers the bit-level encoder (every delta-of-delta bucket boundary, random streams, truncation), the store
against a dict model, the query engine (instant results equal range results at every step), alert timelines with a
fake clock, crash recovery at every truncation point, the HTTP layer both without sockets and over real ones, and a
fuzz test that throws garbage at the parser.

## License

MIT. See [LICENSE](LICENSE).
