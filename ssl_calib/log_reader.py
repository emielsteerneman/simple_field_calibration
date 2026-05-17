"""Reader for the SSL log file format used by ssl-go-tools' ssl-log-player.

Header (16 bytes):
    char[12]   "SSL_LOG_FILE"
    int32 BE   version (= 1)

Then a stream of messages, each:
    int64 BE   receiver timestamp (ns)
    int32 BE   message type id
    int32 BE   payload length N
    bytes[N]   protobuf payload

Files ending in `.gz` are gzip-compressed end-to-end.
"""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator


# Message type IDs (from ssl-go-tools/pkg/persistence/message.go)
MSG_BLANK = 0
MSG_UNKNOWN = 1
MSG_VISION_2010 = 2
MSG_REFEREE_2013 = 3
MSG_VISION_2014 = 4
MSG_VISION_TRACKER_2020 = 5
MSG_INDEX_2021 = 6


@dataclass
class LogMessage:
    timestamp_ns: int
    type_id: int
    payload: bytes


def _open(path: Path) -> BinaryIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    return open(path, "rb")


def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"expected {n} bytes, got {len(buf)}")
    return buf


def iter_messages(path: Path) -> Iterator[LogMessage]:
    """Stream messages from an SSL log file (gz or plain)."""
    with _open(path) as f:
        header = _read_exact(f, 12)
        if header != b"SSL_LOG_FILE":
            raise ValueError(f"not an SSL log file: header={header!r}")
        (version,) = struct.unpack(">i", _read_exact(f, 4))
        if version != 1:
            raise ValueError(f"unsupported log version: {version}")

        while True:
            head = f.read(16)
            if not head:
                return
            if len(head) != 16:
                raise EOFError("truncated message header")
            ts_ns, type_id, length = struct.unpack(">qii", head)
            if length < 0:
                raise ValueError(f"invalid message length: {length}")
            payload = _read_exact(f, length)
            yield LogMessage(ts_ns, type_id, payload)
