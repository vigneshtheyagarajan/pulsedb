"""Gorilla-style compression of (timestamp, value) points.

Timestamps are stored as delta-of-delta in a small number of bits (regular scrape intervals cost one bit per
point). Values are stored as the XOR with the previous value; identical values cost one bit, and values that
share leading and trailing zero bits with the previous XOR reuse its window.
"""
from __future__ import annotations

import struct
from typing import List, Tuple

from .errors import CorruptLog
from .model import Point

_pack = struct.Struct(">d")
_unpack_q = struct.Struct(">Q")


def float_to_bits(v: float) -> int:
    return _unpack_q.unpack(_pack.pack(v))[0]


def bits_to_float(b: int) -> float:
    return _pack.unpack(_unpack_q.pack(b))[0]


class BitWriter:
    def __init__(self) -> None:
        self._bytes = bytearray()
        self._cur = 0
        self._nbits = 0  # bits used in _cur (0..7)

    def write_bit(self, bit: int) -> None:
        self._cur = (self._cur << 1) | (bit & 1)
        self._nbits += 1
        if self._nbits == 8:
            self._bytes.append(self._cur)
            self._cur = 0
            self._nbits = 0

    def write_bits(self, value: int, n: int) -> None:
        """Write the low n bits of value, most significant first."""
        if n < 0 or n > 64:
            raise ValueError("n must be 0..64")
        if n == 0:
            return
        value &= (1 << n) - 1
        # fill the partial byte first
        while n > 0:
            space = 8 - self._nbits
            take = min(space, n)
            chunk = (value >> (n - take)) & ((1 << take) - 1)
            self._cur = (self._cur << take) | chunk
            self._nbits += take
            n -= take
            if self._nbits == 8:
                self._bytes.append(self._cur)
                self._cur = 0
                self._nbits = 0

    def bit_length(self) -> int:
        return len(self._bytes) * 8 + self._nbits

    def getvalue(self) -> bytes:
        """The bytes written so far, the last byte padded with zero bits."""
        if self._nbits:
            return bytes(self._bytes) + bytes([self._cur << (8 - self._nbits)])
        return bytes(self._bytes)


class BitReader:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0  # bit position
        self._total = len(data) * 8

    def read_bit(self) -> int:
        if self._pos >= self._total:
            raise CorruptLog("chunk data ended early")
        byte = self._data[self._pos >> 3]
        bit = (byte >> (7 - (self._pos & 7))) & 1
        self._pos += 1
        return bit

    def read_bits(self, n: int) -> int:
        if n == 0:
            return 0
        if self._pos + n > self._total:
            raise CorruptLog("chunk data ended early")
        value = 0
        remaining = n
        while remaining > 0:
            byte = self._data[self._pos >> 3]
            offset = self._pos & 7
            avail = 8 - offset
            take = min(avail, remaining)
            chunk = (byte >> (avail - take)) & ((1 << take) - 1)
            value = (value << take) | chunk
            self._pos += take
            remaining -= take
        return value

    @property
    def position(self) -> int:
        return self._pos


def _signed(value: int, bits: int) -> int:
    if value >= 1 << (bits - 1):
        value -= 1 << bits
    return value


def _fits(dod: int, bits: int) -> bool:
    return -(1 << (bits - 1)) <= dod <= (1 << (bits - 1)) - 1


class Encoder:
    """Incrementally encodes points. Timestamps must be non-decreasing."""

    def __init__(self) -> None:
        self.w = BitWriter()
        self.count = 0
        self._t = 0
        self._delta = 0
        self._v = 0  # previous value bits
        self._lead = 0xFF  # 0xFF = no window yet
        self._trail = 0

    def add(self, ts: int, value: float) -> None:
        bits = float_to_bits(value)
        if self.count == 0:
            self.w.write_bits(ts, 64)
            self.w.write_bits(bits, 64)
        else:
            delta = ts - self._t
            self._write_dod(delta - self._delta)
            self._delta = delta
            self._write_value(bits)
        self._t = ts
        self._v = bits
        self.count += 1

    def _write_dod(self, dod: int) -> None:
        w = self.w
        if dod == 0:
            w.write_bit(0)
        elif _fits(dod, 7):
            w.write_bits(0b10, 2)
            w.write_bits(dod, 7)
        elif _fits(dod, 9):
            w.write_bits(0b110, 3)
            w.write_bits(dod, 9)
        elif _fits(dod, 12):
            w.write_bits(0b1110, 4)
            w.write_bits(dod, 12)
        else:
            w.write_bits(0b1111, 4)
            w.write_bits(dod, 64)

    def _write_value(self, bits: int) -> None:
        w = self.w
        xor = bits ^ self._v
        if xor == 0:
            w.write_bit(0)
            return
        w.write_bit(1)
        lead = min(64 - xor.bit_length(), 31)
        trail = (xor & -xor).bit_length() - 1
        if self._lead != 0xFF and lead >= self._lead and trail >= self._trail:
            w.write_bit(0)
            sig = 64 - self._lead - self._trail
            w.write_bits(xor >> self._trail, sig)
        else:
            w.write_bit(1)
            sig = 64 - lead - trail
            w.write_bits(lead, 5)
            w.write_bits(sig & 63, 6)  # 64 significant bits is written as 0
            w.write_bits(xor >> trail, sig)
            self._lead = lead
            self._trail = trail

    def finish(self) -> bytes:
        return self.w.getvalue()


def decode(data: bytes, count: int) -> List[Point]:
    """Decode `count` points from data."""
    out: List[Point] = []
    if count == 0:
        return out
    r = BitReader(data)
    t = r.read_bits(64)
    v = r.read_bits(64)
    out.append((t, bits_to_float(v)))
    delta = 0
    lead = 0
    trail = 0
    have_window = False
    for _ in range(count - 1):
        # timestamp
        if r.read_bit() == 0:
            dod = 0
        elif r.read_bit() == 0:
            dod = _signed(r.read_bits(7), 7)
        elif r.read_bit() == 0:
            dod = _signed(r.read_bits(9), 9)
        elif r.read_bit() == 0:
            dod = _signed(r.read_bits(12), 12)
        else:
            dod = _signed(r.read_bits(64), 64)
        delta += dod
        t += delta
        # value
        if r.read_bit() == 1:
            if r.read_bit() == 1:
                lead = r.read_bits(5)
                sig = r.read_bits(6) or 64
                trail = 64 - lead - sig
                have_window = True
            elif not have_window:
                raise CorruptLog("value window reused before it was defined")
            sig = 64 - lead - trail
            v ^= r.read_bits(sig) << trail
        out.append((t, bits_to_float(v)))
    return out


def encode(points: List[Point]) -> bytes:
    enc = Encoder()
    for ts, v in points:
        enc.add(ts, v)
    return enc.finish()


def compression_ratio(points: List[Point]) -> float:
    """Raw size (16 bytes per point) over encoded size."""
    if not points:
        return 1.0
    return (16 * len(points)) / max(1, len(encode(points)))
