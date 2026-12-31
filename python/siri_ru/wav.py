"""RIFF/WAVE, 16-bit mono PCM."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def encode_pcm16_mono(sample_rate: int, samples: np.ndarray) -> bytes:
    """44-byte RIFF/fmt header plus little-endian s16 samples: a whole WAV file in
    memory, which is what the server returns for `response_format: "wav"`."""
    data = np.ascontiguousarray(samples, dtype="<i2").tobytes()
    data_bytes = len(data)
    riff_size = 36 + data_bytes
    if riff_size > 0xFFFFFFFF:
        raise ValueError("WAV file too large")
    byte_rate = sample_rate * 2
    head = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", riff_size, b"WAVE", b"fmt ", 16, 1, 1, sample_rate, byte_rate, 2, 16,
                       b"data", data_bytes)
    return head + data


def write_pcm16_mono(path: Path, sample_rate: int, samples: np.ndarray) -> None:
    path = Path(path)
    try:
        path.write_bytes(encode_pcm16_mono(sample_rate, samples))
    except OSError as e:
        raise RuntimeError(f"Failed writing WAV {str(path)!r}: {e}") from None


def decode_pcm16_mono(data: bytes) -> tuple[int, np.ndarray]:
    """(sample rate, samples) of a RIFF/WAVE file with 16-bit mono PCM data."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    i = 12
    rate = None
    while i + 8 <= len(data):
        (chunk_len,) = struct.unpack_from("<I", data, i + 4)
        kind = data[i:i + 4]
        if kind == b"fmt ":
            fmt, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", data, i + 8)
            if fmt != 1 or channels != 1 or bits != 16:
                raise ValueError("not 16-bit mono PCM")
        elif kind == b"data":
            if rate is None:
                raise ValueError("the fmt chunk does not come first")
            pcm = np.frombuffer(data, dtype="<i2", count=chunk_len // 2, offset=i + 8).copy()
            return rate, pcm
        i += 8 + chunk_len + chunk_len % 2
    raise ValueError("no data chunk")
