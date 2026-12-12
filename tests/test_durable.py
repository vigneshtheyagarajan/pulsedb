from __future__ import annotations

import json
import os

import pytest

from pulsedb.durable import Durable, read_log
from pulsedb.errors import CorruptLog
from pulsedb.index import Matcher
from pulsedb.store import Store

from helpers import T0, fill


def dump(store):
    out = {}
    for ref in store.series_refs():
        s = store.get(ref.name, ref.as_dict(with_name=False))
        out[ref.key] = list(s.iter_all())
    return out


def open_db(path, **kw):
    st = Store(**kw)
    return st, Durable(st, str(path)).open()


def test_writes_survive_a_restart(tmp_path):
    st, d = open_db(tmp_path)
    fill(st, "cpu", {"host": "a"}, [1, 2, 3])
    fill(st, "mem", None, [9, 8])
    before = dump(st)
    d.close()
    st2, d2 = open_db(tmp_path)
    assert dump(st2) == before and d2.recovered == 5
    d2.close()


def test_sequence_continues_after_restart(tmp_path):
    st, d = open_db(tmp_path)
    fill(st, "m", None, [1, 2])
    assert d.sequence == 2
    d.close()
    st2, d2 = open_db(tmp_path)
    assert d2.sequence == 2
    st2.write("m", None, T0 + 99_000, 5)
    assert d2.sequence == 3
    d2.close()
    records, valid, torn = read_log(str(tmp_path / Durable.LOG))
    assert [n for n, _ in records] == [1, 2, 3] and torn == 0


def test_recovery_does_not_relog_replayed_writes(tmp_path):
    st, d = open_db(tmp_path)
    fill(st, "m", None, [1, 2, 3])
    d.close()
    size = os.path.getsize(tmp_path / Durable.LOG)
    st2, d2 = open_db(tmp_path)
    d2.close()
    assert os.path.getsize(tmp_path / Durable.LOG) == size


def test_torn_tail_is_dropped_and_repaired(tmp_path):
    st, d = open_db(tmp_path)
    fill(st, "m", None, [1, 2, 3])
    d.close()
    log = tmp_path / Durable.LOG
    with open(log, "ab") as fh:
        fh.write(b'{"n":4,"k":123,"r":{"w":["m",1,')  # a crash mid-write
    st2, d2 = open_db(tmp_path)
    assert d2.recovered == 3
    st2.write("m", None, T0 + 500_000, 7)
    d2.close()
    records, _, torn = read_log(str(log))
    assert [n for n, _ in records] == [1, 2, 3, 4] and torn == 0


def test_every_truncation_point_recovers_a_prefix(tmp_path):
    st, d = open_db(tmp_path)
    fill(st, "m", {"a": "1"}, range(8))
    d.close()
    raw = (tmp_path / Durable.LOG).read_bytes()
    full = dump(st)
    for cut in range(0, len(raw) + 1, 7):
        sub = tmp_path / f"cut{cut}"
        sub.mkdir()
        (sub / Durable.LOG).write_bytes(raw[:cut])
        st2, d2 = open_db(sub)
        got = dump(st2).get('m{a="1"}', [])
        assert got == full['m{a="1"}'][: len(got)]
        d2.close()


def test_corruption_in_the_middle_is_an_error(tmp_path):
    st, d = open_db(tmp_path)
    fill(st, "m", None, [1, 2, 3, 4])
    d.close()
    log = tmp_path / Durable.LOG
    lines = log.read_text().splitlines()
    rec = json.loads(lines[1])
    rec["r"]["w"][2] = 999.0  # change the value but keep the old checksum
    lines[1] = json.dumps(rec)
    log.write_text("\n".join(lines) + "\n")
    with pytest.raises(CorruptLog):
        Durable(Store(), str(tmp_path)).open()


def test_a_gap_in_the_sequence_is_an_error(tmp_path):
    st, d = open_db(tmp_path)
    fill(st, "m", None, [1, 2, 3])
    d.close()
    log = tmp_path / Durable.LOG
    lines = log.read_text().splitlines()
    del lines[1]
    log.write_text("\n".join(lines) + "\n")
    with pytest.raises(CorruptLog, match="expected record 2"):
        Durable(Store(), str(tmp_path)).open()


def test_snapshot_restarts_the_log_and_recovers(tmp_path):
    st, d = open_db(tmp_path)
    fill(st, "m", {"a": "1"}, range(50))
    assert d.snapshot() == 50
    assert os.path.getsize(tmp_path / Durable.LOG) == 0
    fill(st, "m", {"a": "1"}, [100, 101], start=T0 + 1_000_000)
    before = dump(st)
    d.close()
    st2, d2 = open_db(tmp_path)
    assert dump(st2) == before
    assert d2.snapshot_n == 50 and d2.recovered == 2
    d2.close()


def test_crash_between_snapshot_and_log_truncation_loses_and_duplicates_nothing(tmp_path):
    st, d = open_db(tmp_path)
    fill(st, "m", None, range(10))
    log_copy = (tmp_path / Durable.LOG).read_bytes()
    d.snapshot()
    d.close()
    (tmp_path / Durable.LOG).write_bytes(log_copy)  # the truncation never happened
    st2, d2 = open_db(tmp_path)
    assert dump(st2) == dump(st) and d2.recovered == 0
    d2.close()


def test_snapshot_survives_a_stray_tmp_file(tmp_path):
    st, d = open_db(tmp_path)
    fill(st, "m", None, [1, 2])
    d.snapshot()
    d.close()
    (tmp_path / (Durable.SNAP + ".tmp")).write_text("garbage")
    st2, d2 = open_db(tmp_path)
    assert len(dump(st2)["m"]) == 2
    d2.close()


def test_damaged_snapshot_is_reported(tmp_path):
    st, d = open_db(tmp_path)
    fill(st, "m", None, [1, 2])
    d.snapshot()
    d.close()
    (tmp_path / Durable.SNAP).write_text("not json\n")
    with pytest.raises(CorruptLog):
        Durable(Store(), str(tmp_path)).open()
    (tmp_path / Durable.SNAP).write_text('{"n":2,"format":1}\n{"s":"m","p":\n')
    with pytest.raises(CorruptLog):
        Durable(Store(), str(tmp_path)).open()


def test_deletes_are_durable(tmp_path):
    st, d = open_db(tmp_path)
    fill(st, "m", {"a": "1"}, [1])
    fill(st, "m", {"a": "2"}, [1])
    assert d.delete_series("m", [Matcher("a", "=", "1")]) == 1
    d.close()
    st2, d2 = open_db(tmp_path)
    assert list(dump(st2)) == ['m{a="2"}']
    d2.close()


def test_deleted_series_do_not_come_back_from_a_snapshot_either(tmp_path):
    st, d = open_db(tmp_path)
    fill(st, "m", {"a": "1"}, [1])
    fill(st, "n", None, [1])
    d.delete_series("m")
    d.snapshot()
    d.close()
    st2, d2 = open_db(tmp_path)
    assert list(dump(st2)) == ["n"]
    d2.close()


def test_rejected_writes_are_not_logged(tmp_path):
    st, d = open_db(tmp_path, chunk_size=3)
    for i in range(6):
        st.write("m", None, T0 + i * 1000, i)
    st.write("m", None, T0, 1, strict=False)  # out of order, refused
    n = d.sequence
    st.write("m", None, T0, 1, strict=False)
    assert d.sequence == n
    d.close()


def test_context_manager_and_fsync_batching(tmp_path):
    st = Store()
    with Durable(st, str(tmp_path), sync_every=3) as d:
        fill(st, "m", None, range(7))
        assert d._pending == 1
    assert len(read_log(str(tmp_path / Durable.LOG))[0]) == 7


def test_unknown_record_type_is_corruption(tmp_path):
    from pulsedb.durable import _line

    (tmp_path / Durable.LOG).write_text(_line(1, {"zzz": 1}))
    with pytest.raises(CorruptLog):
        Durable(Store(), str(tmp_path)).open()


def test_read_log_missing_file(tmp_path):
    assert read_log(str(tmp_path / "nope")) == ([], 0, 0)


def test_label_values_with_quotes_and_unicode_survive(tmp_path):
    st, d = open_db(tmp_path)
    st.write("m", {"msg": 'say "hi"\\ there', "city": "Zürich"}, T0, 1.5)
    before = dump(st)
    d.close()
    st2, d2 = open_db(tmp_path)
    assert dump(st2) == before
    d2.close()
