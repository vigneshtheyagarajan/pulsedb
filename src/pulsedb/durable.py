"""Durability: a write-ahead log plus periodic snapshots.

Every accepted write is appended to the log as one JSON line carrying a sequence number and a CRC32. A snapshot
stores every point and the sequence number of the last log record it contains; once a snapshot is safely on disk the
log is restarted. Recovery loads the snapshot and replays only log records newer than it, so a crash at any moment
(including between writing the snapshot and truncating the log) loses nothing that was acknowledged.
"""
from __future__ import annotations

import json
import os
import zlib
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .errors import CorruptLog
from .model import parse_series_key
from .store import Store


def _crc(body: str) -> int:
    return zlib.crc32(body.encode("utf-8")) & 0xFFFFFFFF


def _line(n: int, rec: Any) -> str:
    body = json.dumps(rec, separators=(",", ":"), sort_keys=True)
    return f'{{"n":{n},"k":{_crc(body)},"r":{body}}}\n'


def read_log(path: str) -> Tuple[List[Tuple[int, Any]], int, int]:
    """Read every intact record. Returns (records, bytes that are valid, bytes of torn tail).

    A damaged *final* line is the signature of a crash mid-write and is dropped. Damage anywhere else, or a gap in
    the sequence, means the file was altered and raises CorruptLog."""
    if not os.path.exists(path):
        return [], 0, 0
    with open(path, "rb") as fh:
        raw = fh.read()
    records: List[Tuple[int, Any]] = []
    offset = 0
    expected: Optional[int] = None
    lines = raw.split(b"\n")
    for i, chunk in enumerate(lines):
        if chunk == b"":
            offset += 1 if i < len(lines) - 1 else 0
            continue
        is_last = i == len(lines) - 1 or (i == len(lines) - 2 and lines[-1] == b"")
        try:
            obj = json.loads(chunk)
            body = json.dumps(obj["r"], separators=(",", ":"), sort_keys=True)
            if _crc(body) != obj["k"]:
                raise ValueError("checksum")
            n = obj["n"]
        except (ValueError, KeyError, TypeError):
            if is_last:
                return records, offset, len(raw) - offset
            raise CorruptLog(f"{path}: damaged record on line {i + 1}")
        if expected is not None and n != expected:
            raise CorruptLog(f"{path}: expected record {expected}, found {n}")
        expected = n + 1
        records.append((n, obj["r"]))
        offset += len(chunk) + 1
    return records, offset, 0


class Durable:
    """Attach a store to a directory: recover on open, then log every write."""

    LOG = "pulse.wal"
    SNAP = "pulse.snap"

    def __init__(self, store: Store, directory: str, sync_every: int = 0) -> None:
        self.store = store
        self.dir = directory
        self.sync_every = sync_every
        os.makedirs(directory, exist_ok=True)
        self.log_path = os.path.join(directory, self.LOG)
        self.snap_path = os.path.join(directory, self.SNAP)
        self._fh = None
        self._n = 0
        self._pending = 0
        self._replaying = False
        self.recovered = 0
        self.snapshot_n = 0
        self._unsubscribe = None

    # ---- lifecycle ----

    def open(self) -> "Durable":
        self._load_snapshot()
        records, valid, torn = read_log(self.log_path)
        if torn:
            with open(self.log_path, "r+b") as fh:
                fh.truncate(valid)
        self._replaying = True
        try:
            for n, rec in records:
                self._n = max(self._n, n)
                if n <= self.snapshot_n:
                    continue
                self._apply(rec)
                self.recovered += 1
        finally:
            self._replaying = False
        self._n = max(self._n, self.snapshot_n)
        self._fh = open(self.log_path, "ab")
        self._unsubscribe = self.store.subscribe(self._on_write)
        return self

    def close(self) -> None:
        if self._unsubscribe:
            self._unsubscribe()
            self._unsubscribe = None
        if self._fh:
            self._fh.flush()
            os.fsync(self._fh.fileno())
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "Durable":
        return self.open()

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---- logging ----

    def _on_write(self, ref, ts: int, value: float) -> None:
        if self._replaying:
            return
        self._append({"w": [ref.key, ts, value]})

    def _append(self, rec: Any) -> None:
        if self._fh is None:
            return
        self._n += 1
        self._fh.write(_line(self._n, rec).encode("utf-8"))
        self._pending += 1
        if self.sync_every and self._pending >= self.sync_every:
            self.sync()

    def sync(self) -> None:
        if self._fh:
            self._fh.flush()
            os.fsync(self._fh.fileno())
            self._pending = 0

    def delete_series(self, name: str, matchers=()) -> int:
        """Delete series and record it so recovery does not bring them back."""
        n = self.store.delete_series(name, matchers)
        if n:
            self._append({"d": [name, [[m.label, m.op, m.value] for m in matchers]]})
        return n

    def _apply(self, rec: Any) -> None:
        if "w" in rec:
            key, ts, value = rec["w"]
            name, labels = parse_series_key(key)
            self.store.write(name, dict(labels), ts, value, strict=False)
        elif "d" in rec:
            from .index import Matcher

            name, ms = rec["d"]
            self.store.delete_series(name, [Matcher(a, b, c) for a, b, c in ms])
        else:
            raise CorruptLog(f"unknown log record {rec!r}")

    # ---- snapshots ----

    def snapshot(self) -> int:
        """Write a snapshot of the whole store and restart the log. Returns the number of points saved."""
        self.sync()
        total = 0
        tmp = self.snap_path + ".tmp"
        with self.store.lock():
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"n": self._n, "format": 1}) + "\n")
                for ref in self.store.series_refs():
                    s = self.store.get(ref.name, ref.as_dict(with_name=False))
                    pts = list(s.iter_all()) if s else []
                    if not pts:
                        continue
                    fh.write(json.dumps({"s": ref.key, "p": pts}, separators=(",", ":")) + "\n")
                    total += len(pts)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.snap_path)
            self.snapshot_n = self._n
            # the snapshot now covers everything logged so far: start a fresh log
            if self._fh:
                self._fh.close()
            with open(self.log_path, "wb") as fh:
                fh.truncate(0)
            self._fh = open(self.log_path, "ab")
        return total

    def _load_snapshot(self) -> None:
        if not os.path.exists(self.snap_path):
            return
        with open(self.snap_path, "r", encoding="utf-8") as fh:
            header = fh.readline()
            try:
                meta = json.loads(header)
                self.snapshot_n = int(meta["n"])
            except (ValueError, KeyError, TypeError):
                raise CorruptLog(f"{self.snap_path}: bad header")
            for lineno, line in enumerate(fh, 2):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    name, labels = parse_series_key(obj["s"])
                    pts = obj["p"]
                except (ValueError, KeyError, TypeError):
                    raise CorruptLog(f"{self.snap_path}: damaged series on line {lineno}")
                labels_d = dict(labels)
                for ts, v in pts:
                    self.store.write(name, labels_d, ts, v, strict=False)

    @property
    def sequence(self) -> int:
        return self._n
