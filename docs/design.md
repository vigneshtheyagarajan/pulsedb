# Design notes

## Storage

A series holds a *head* (a plain list of at most `chunk_size` points, default 120) and a list of *sealed chunks*. When
the head fills it is compressed into an immutable chunk. Reads decode only chunks whose `[min_ts, max_ts]` overlap the
requested range. Writes are cheap because the head is uncompressed; memory is small because everything older is
compressed.

Ordering rules, chosen to match how scrapers and agents behave:

* A point newer than everything stored is appended.
* A point with the same timestamp as one in the head replaces it (retries and re-sends are idempotent).
* An older point inside the head is inserted in order.
* A point older than the newest sealed chunk's end is **refused** (`OutOfOrder`, HTTP 409). Rewriting a sealed chunk
  would mean re-encoding it; the cost is not worth it for data that arrives that late.

### Compression

Timestamps: the first is stored whole, the second as a delta, and every later one as the *delta of the delta* in one of
five widths (1 bit for 0, then 2+7, 3+9, 4+12, 4+64 bits for larger changes). A scraper hitting a 15 s interval costs
about one bit per timestamp. Values: XOR with the previous value; 0 is one bit, a value that fits the previous
leading/trailing-zero window is a control bit plus the window, otherwise a new window is written. Constant gauges and
slowly changing counters compress 30x or more; noisy floats about 1.5-2.5x.

## Index

`Index` keeps postings (sets of series ids) per `label=value`, plus `by_name`. A selection starts from the name
postings (or all series), intersects the positive equality matchers, then tests the remaining matchers against each
candidate. A matcher that accepts the empty string (`host!="x"`, `host=~".*"`) also matches series that lack the label,
which is what makes `{dc=""}` mean "no dc label".

## Queries

`query.py` is a recursive-descent parser with precedence climbing (`^` right associative; comparison below arithmetic).
Evaluation yields either a float or a list of `Sample(labels, value)`.

* Range functions evaluate over `(t - range, t]`, open on the left, so a 60 s window at a 10 s interval holds six
  points, not seven.
* Functions drop `__name__`; aggregations keep only the grouping labels.
* NaN results (division by zero, `sqrt(-1)`) are dropped from vectors rather than returned.
* A range query fetches each selector **once** for the whole span and then slices the fetched points per step with
  `bisect`. The test suite checks that this gives the same answer as running an instant query at each step.

## Alerts

An alert is keyed by `(rule name, labels)`. The first evaluation that returns a series makes it `pending`; once
`for_ms` has elapsed with the series continuously present it becomes `firing` and a notification is sent once. While
firing, `repeat` notifications are sent every `repeat_ms` if configured. When the series disappears a `resolved`
notification is sent, but only for alerts that were firing and had been notified. A silence suppresses notifications
but not state: when it expires an alert that is still firing sends its (delayed) `firing` notification.

A query error is recorded on the rule (`last_error`) and never raised, so one broken rule cannot stop the others.

## Durability

Every accepted write is appended to `pulse.wal` as `{"n": seq, "k": crc32(body), "r": body}`. Recovery:

1. Load `pulse.snap` (header holds the sequence number it covers).
2. Read the log. A bad **last** line is a torn write from a crash and is truncated away. A bad line anywhere else, or a
   sequence gap, raises `CorruptLog`: that is tampering or disk damage, not a crash.
3. Replay records with `n > snapshot_n`.

A snapshot is written to a temporary file, fsynced, and renamed over the old one; only then is the log truncated. If the
process dies in between, the next start sees a log whose records are all `<= snapshot_n` and skips them, so nothing is
lost and nothing is applied twice. `sync_every` controls fsync batching: 0 leaves it to `close()` and snapshots, which
trades a small window of loss on power failure for write speed.

## Concurrency

`Store` has one re-entrant lock. Reads copy the points they need while holding it, so queries never see a half-sealed
chunk. HTTP uses `ThreadingHTTPServer`; one background thread calls `Service.tick()` every second (rollups, alert
evaluation, retention, periodic snapshots).

## Non-goals

No clustering, no downsampling of old data on its own (use rollups), no out-of-order backfill into sealed chunks, no
TLS (put it behind a proxy).
