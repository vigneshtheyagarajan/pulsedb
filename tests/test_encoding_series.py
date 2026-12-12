from __future__ import annotations

import math
import random
import struct

import pytest

from pulsedb.encoding import BitReader, BitWriter, Encoder, bits_to_float, compression_ratio, decode, encode, float_to_bits
from pulsedb.errors import CorruptLog
from pulsedb.series import Chunk, Series

from helpers import T0


# --- bit io -------------------------------------------------------------------------------------


def test_bit_writer_and_reader_round_trip_mixed_widths():
    w = BitWriter()
    items = [(1, 1), (0b101, 3), (0xABCD, 16), (0, 5), (2 ** 64 - 1, 64), (5, 7), (1, 1)]
    for v, n in items:
        w.write_bits(v, n)
    r = BitReader(w.getvalue())
    for v, n in items:
        assert r.read_bits(n) == v


def test_bit_writer_masks_to_width():
    w = BitWriter()
    w.write_bits(0xFF, 4)
    assert BitReader(w.getvalue()).read_bits(4) == 0xF


def test_bit_writer_length_and_padding():
    w = BitWriter()
    w.write_bit(1)
    assert w.bit_length() == 1
    assert w.getvalue() == bytes([0b10000000])
    w.write_bits(0, 7)
    assert w.bit_length() == 8
    assert len(w.getvalue()) == 1


def test_bit_writer_rejects_bad_widths():
    with pytest.raises(ValueError):
        BitWriter().write_bits(1, 65)
    with pytest.raises(ValueError):
        BitWriter().write_bits(1, -1)
    BitWriter().write_bits(1, 0)  # zero bits is a no-op


def test_bit_reader_detects_truncation():
    r = BitReader(b"\x00")
    r.read_bits(8)
    with pytest.raises(CorruptLog):
        r.read_bit()
    with pytest.raises(CorruptLog):
        BitReader(b"\x00").read_bits(9)


def test_float_bits_round_trip_including_special_values():
    for v in [0.0, -0.0, 1.5, -1e-300, 1e300, math.pi, float("inf"), float("-inf")]:
        assert bits_to_float(float_to_bits(v)) == v
    assert math.isnan(bits_to_float(float_to_bits(float("nan"))))
    assert math.copysign(1, bits_to_float(float_to_bits(-0.0))) == -1


# --- compression --------------------------------------------------------------------------------


def roundtrip(points):
    return decode(encode(points), len(points))


def test_empty_and_single_point():
    assert decode(b"", 0) == []
    assert roundtrip([(T0, 1.5)]) == [(T0, 1.5)]


def test_regular_series_round_trips():
    pts = [(T0 + i * 10_000, float(i)) for i in range(300)]
    assert roundtrip(pts) == pts


def test_constant_value_regular_interval_compresses_hard():
    pts = [(T0 + i * 15_000, 42.0) for i in range(500)]
    assert roundtrip(pts) == pts
    # one bit for the timestamp and one for the value per point after the first
    assert len(encode(pts)) < 200
    assert compression_ratio(pts) > 30


def test_irregular_timestamps_and_jitter():
    r = random.Random(3)
    t = T0
    pts = []
    for _ in range(400):
        t += 10_000 + r.choice([0, 0, 0, 1, -1, 7, -63, 64, 100, 4000, 90_000, 3_000_000])
        pts.append((t, r.random() * 100))
    assert roundtrip(pts) == pts


def test_every_dod_width_boundary():
    # deltas chosen so the delta-of-delta lands on each bucket edge: 0, +/-63..64, +/-255..256, +/-2047..2048, large
    deltas = [1000, 1000, 1064, 1000, 937, 1256, 1000, 745, 3048, 1000, 0, 1000]
    t = T0
    pts = []
    for d in deltas:
        t += d
        pts.append((t, 1.0))
    assert roundtrip([(T0, 0.0)] + pts) == [(T0, 0.0)] + pts


def test_large_negative_and_positive_dod():
    pts = [(T0, 1.0), (T0 + 10, 2.0), (T0 + 10 + 10**12, 3.0), (T0 + 20 + 10**12, 4.0)]
    assert roundtrip(pts) == pts


def test_duplicate_timestamps_are_encodable():
    pts = [(T0, 1.0), (T0, 2.0), (T0 + 1, 3.0)]
    assert roundtrip(pts) == pts


def test_value_patterns_exercise_all_xor_paths():
    values = [1.0, 1.0, 1.5, 1.5, 2.0, -2.0, 0.0, 1e-300, 1e300, 3.14159, 3.14160, 3.14160, float("nan"), 7.0]
    pts = [(T0 + i * 1000, v) for i, v in enumerate(values)]
    out = roundtrip(pts)
    for (t1, v1), (t2, v2) in zip(pts, out):
        assert t1 == t2
        assert (math.isnan(v1) and math.isnan(v2)) or v1 == v2


def test_full_64_bit_xor_window():
    # xor with all 64 bits significant: the sign bit and the lowest mantissa bit both change
    a = struct.unpack(">d", struct.pack(">Q", 0x0000000000000001))[0]
    b = struct.unpack(">d", struct.pack(">Q", 0x8000000000000000))[0]
    pts = [(T0, a), (T0 + 1, b)]
    assert [bits for _, bits in [(t, float_to_bits(v)) for t, v in roundtrip(pts)]] == [float_to_bits(a), float_to_bits(b)]


def test_window_reuse_and_reset():
    base = 100.0
    pts = [(T0 + i, base + (i % 3) * 0.25) for i in range(60)]
    assert roundtrip(pts) == pts


def test_decode_rejects_truncated_data():
    data = encode([(T0 + i * 1000, float(i * i)) for i in range(50)])
    with pytest.raises(CorruptLog):
        decode(data[: len(data) // 2], 50)


def test_incremental_encoder_matches_batch_encode():
    pts = [(T0 + i * 7000, math.sin(i / 3)) for i in range(100)]
    enc = Encoder()
    for t, v in pts:
        enc.add(t, v)
    assert enc.finish() == encode(pts)
    assert enc.count == 100


@pytest.mark.parametrize("seed", range(12))
def test_random_streams_round_trip(seed):
    r = random.Random(seed)
    t = r.randrange(0, 2 ** 40)
    pts = []
    for _ in range(r.randrange(1, 300)):
        t += r.choice([1, 10, 1000, 15_000, 15_000, 15_000, 60_000, r.randrange(1, 10 ** 9)])
        kind = r.random()
        v = r.choice([0.0, 1.0, -1.0]) if kind < 0.3 else r.gauss(0, 1) * 10 ** r.randrange(-5, 8)
        pts.append((t, v))
    assert roundtrip(pts) == pts


# --- chunks and series --------------------------------------------------------------------------


def test_chunk_seal_and_read_back():
    pts = [(T0 + i * 1000, float(i)) for i in range(20)]
    c = Chunk.seal(pts)
    assert (c.count, c.min_ts, c.max_ts) == (20, pts[0][0], pts[-1][0])
    assert c.points() == pts
    assert c.size == len(c.data)


def test_series_appends_in_order_and_seals_chunks():
    s = Series(chunk_size=10)
    for i in range(25):
        assert s.append(T0 + i * 1000, float(i)) == Series.OK
    assert len(s) == 25
    assert len(s.chunks) == 2
    assert len(s.head) == 5
    assert s.range(0, 10 ** 15) == [(T0 + i * 1000, float(i)) for i in range(25)]
    assert s.first_ts == T0
    assert s.last_ts == T0 + 24_000
    assert s.last == (T0 + 24_000, 24.0)


def test_series_chunk_size_validation():
    with pytest.raises(ValueError):
        Series(chunk_size=1)


def test_series_replaces_a_point_with_the_same_timestamp_in_the_head():
    s = Series(chunk_size=10)
    s.append(T0, 1.0)
    s.append(T0 + 1000, 2.0)
    assert s.append(T0 + 1000, 9.0) == Series.REPLACED
    assert s.range(0, 10 ** 15)[-1] == (T0 + 1000, 9.0)
    assert len(s) == 2


def test_series_accepts_out_of_order_points_inside_the_head():
    s = Series(chunk_size=10)
    for ts in (T0 + 3000, T0 + 1000, T0 + 2000):
        assert s.append(ts, float(ts)) == Series.OK
    assert [p[0] for p in s.range(0, 10 ** 15)] == [T0 + 1000, T0 + 2000, T0 + 3000]


def test_series_refuses_points_older_than_the_sealed_data():
    s = Series(chunk_size=5)
    for i in range(7):
        s.append(T0 + i * 1000, 1.0)
    assert s.append(T0 + 500, 1.0) == Series.OUT_OF_ORDER
    assert len(s) == 7


def test_series_head_empty_after_seal_refuses_old_points():
    s = Series(chunk_size=5)
    for i in range(5):
        s.append(T0 + i * 1000, 1.0)
    assert s.head == []
    assert s.append(T0 + 2000, 5.0) == Series.OUT_OF_ORDER
    assert s.append(T0 + 5000, 5.0) == Series.OK


def test_series_range_boundaries_are_inclusive():
    s = Series(chunk_size=4)
    for i in range(10):
        s.append(T0 + i * 1000, float(i))
    got = s.range(T0 + 2000, T0 + 6000)
    assert [p[0] for p in got] == [T0 + k * 1000 for k in range(2, 7)]
    assert s.range(T0 + 100_000, T0 + 200_000) == []
    assert s.range(0, T0 - 1) == []


def test_series_latest_before_respects_the_lookback():
    s = Series(chunk_size=4)
    for i in range(10):
        s.append(T0 + i * 1000, float(i))
    assert s.latest_before(T0 + 5500, 10_000) == (T0 + 5000, 5.0)
    assert s.latest_before(T0 + 5000, 10_000) == (T0 + 5000, 5.0)
    assert s.latest_before(T0 + 50_000, 10_000) is None
    assert s.latest_before(T0 - 1, 10_000) is None
    # reaching into a sealed chunk
    assert s.latest_before(T0 + 2500, 10_000) == (T0 + 2000, 2.0)
    assert s.latest_before(T0 + 2500, 400) is None


def test_series_drop_before_trims_chunks_and_head():
    s = Series(chunk_size=10)
    for i in range(35):
        s.append(T0 + i * 1000, float(i))
    removed = s.drop_before(T0 + 15_000)
    assert removed == 15
    assert len(s) == 20
    assert s.first_ts == T0 + 15_000
    assert [p[0] for p in s.iter_all()] == [T0 + i * 1000 for i in range(15, 35)]
    assert s.drop_before(T0 + 10 ** 9) == 20
    assert len(s) == 0 and s.last is None


def test_series_compression_beats_raw_size():
    s = Series(chunk_size=120)
    for i in range(1200):
        s.append(T0 + i * 15_000, float(i % 5))
    assert s.compressed_bytes() < s.raw_bytes() / 5
    pts, chunks, comp = s.stats()
    assert pts == 1200 and chunks == 10 and comp == s.compressed_bytes()


def test_series_empty_edge_cases():
    s = Series()
    assert s.last is None and s.first_ts is None and s.last_ts is None
    assert s.range(0, 10 ** 15) == []
    assert s.latest_before(T0, 1000) is None
    assert s.drop_before(T0) == 0
