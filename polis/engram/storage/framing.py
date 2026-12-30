"""Length- and checksum-framed byte records, the unit of every Engram file.

A frame is::

    [u32 length][u32 crc32(payload)][payload]

little-endian, with ``payload`` usually compact JSON. The WAL is a sequence
of frames (one per append batch); a segment is a header, one frame per
record, and two footer frames (see :mod:`.segment`).

The reader is built for crash recovery: it walks frames from the start and
stops at the first one that is torn (runs past the end of the data) or
corrupt (zero or absurd length, CRC mismatch, payload that is not JSON). It
reports the length of the good prefix, so the caller can truncate the file
there and lose only the batch that was being written when the process died.
A zero length is treated as corrupt on purpose: a block of zeros (what some
file systems show after a crash) would otherwise parse as an empty frame
with a valid CRC (``crc32(b"") == 0``).
"""

from __future__ import annotations

import json
import struct
import zlib
from typing import Any, Iterator, Optional

HEADER = struct.Struct("<II")
HEADER_SIZE = HEADER.size          # 8 bytes
MAX_PAYLOAD = 1 << 30              # 1 GiB: anything larger is a corrupt length field


class FrameError(ValueError):
    """A frame that should be whole (e.g. read from a segment by offset) is not."""


def dumps(obj: Any) -> bytes:
    """Compact JSON bytes (no spaces, UTF-8, non-JSON values via ``str``)."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, default=str).encode()


def encode(payload: bytes) -> bytes:
    """Frame raw payload bytes."""
    if not payload:
        raise FrameError("empty payload cannot be framed")
    if len(payload) > MAX_PAYLOAD:
        raise FrameError(f"payload of {len(payload)} bytes is too large")
    return HEADER.pack(len(payload), zlib.crc32(payload)) + payload


def encode_json(obj: Any) -> bytes:
    """Frame ``obj`` as compact JSON."""
    return encode(dumps(obj))


def check(buf: bytes | bytearray | memoryview, offset: int = 0) -> Optional[tuple[bytes, int]]:
    """Validate the frame at ``offset``. Returns ``(payload, next_offset)``, or
    None if the frame is torn or corrupt (JSON is not checked here)."""
    end = len(buf)
    if offset + HEADER_SIZE > end:
        return None
    length, crc = HEADER.unpack_from(buf, offset)
    if length == 0 or length > MAX_PAYLOAD:
        return None
    start = offset + HEADER_SIZE
    stop = start + length
    if stop > end:
        return None
    payload = bytes(buf[start:stop])
    if zlib.crc32(payload) != crc:
        return None
    return payload, stop


def decode(buf: bytes | bytearray | memoryview) -> Any:
    """Decode one whole frame (exactly ``buf``) and return its JSON payload.
    Raises :class:`FrameError` if it is torn, corrupt or has trailing bytes."""
    got = check(buf, 0)
    if got is None or got[1] != len(buf):
        raise FrameError("torn or corrupt frame")
    try:
        return json.loads(got[0])
    except ValueError as e:
        raise FrameError(f"frame payload is not JSON: {e}") from None


def iter_frames(buf: bytes | bytearray | memoryview, start: int = 0) -> Iterator[tuple[int, int, bytes]]:
    """Yield ``(offset, next_offset, payload)`` for each good frame from
    ``start``, stopping silently at the first torn or corrupt one."""
    off = start
    while True:
        got = check(buf, off)
        if got is None:
            return
        payload, nxt = got
        yield off, nxt, payload
        off = nxt


def read_frames(buf: bytes | bytearray | memoryview, start: int = 0) -> tuple[list[tuple[int, Any]], int]:
    """Decode every good frame from ``start``.

    Returns ``(frames, good_len)`` where ``frames`` is a list of
    ``(offset, json_payload)`` and ``good_len`` is the byte length of the good
    prefix (``start`` plus the bytes of every good frame). Everything from
    ``good_len`` on is a torn or corrupt tail."""
    out: list[tuple[int, Any]] = []
    good = start
    for off, nxt, payload in iter_frames(buf, start):
        try:
            obj = json.loads(payload)
        except ValueError:
            break
        out.append((off, obj))
        good = nxt
    return out, good
