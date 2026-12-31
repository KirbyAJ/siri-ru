"""MPEG Layer III for the speech server, through LAME (`lameenc`)."""

from __future__ import annotations

import numpy as np

try:
    import lameenc
except ImportError:  # pragma: no cover - the CLI works without it, the server's mp3 does not
    lameenc = None  # type: ignore[assignment]

# MPEG audio frame header: the bitrates of Layer III in kbps, by version and index
_BITRATES_V1 = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
_BITRATES_V2 = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)
_RATES = {3: (44100, 48000, 32000), 2: (22050, 24000, 16000), 0: (11025, 12000, 8000)}  # by version bits


def _need_lame() -> None:
    if lameenc is None:
        raise RuntimeError("mp3 needs the lameenc package: pip install lameenc")


class Mp3Encoder:
    """MPEG Layer III, CBR, mono, fed sentence by sentence.  At 24 kHz this is MPEG-2 (576
    samples per frame).  LAME may open its stream with an Info tag frame so players skip
    the codec delay; `push` leaves it out: its frame and byte counts are only known at the
    end, and sent early they read "192 bytes", which makes decoders that trust them (Core
    Audio) stop right there.  A whole file (`encode_pcm16_mono`) keeps the tag."""

    def __init__(self, bitrate_kbps: int = 64, sample_rate: int = 24000):
        _need_lame()
        self.enc = lameenc.Encoder()
        self.enc.set_bit_rate(bitrate_kbps)
        self.enc.set_in_sample_rate(sample_rate)
        self.enc.set_channels(1)
        self.enc.set_quality(5)
        self._tag_pending = True

    def push(self, pcm: np.ndarray) -> bytes:
        """The samples of the text so far -> the bytes that are final so far."""
        return self._without_tag(bytes(self.enc.encode(np.ascontiguousarray(pcm, dtype=np.int16))))

    def finish(self) -> bytes:
        """The end of the text -> what the encoder had held back (lameenc appends a trailer
        that is no audio frame; it is left out)."""
        return _without_trailer(bytes(self.enc.flush()))

    def _without_tag(self, out: bytes) -> bytes:
        if self._tag_pending and out:
            self._tag_pending = False
            n = _frame_length(out)
            if n and (b"Xing" in out[:n] or b"Info" in out[:n]):
                return out[n:]
        return out


def _frame_length(data: bytes) -> int:
    """The length in bytes of the MPEG audio frame at the start of `data` (0 if it is not one)."""
    if len(data) < 4 or data[0] != 0xFF or (data[1] & 0xE0) != 0xE0:
        return 0
    version = (data[1] >> 3) & 3
    layer = (data[1] >> 1) & 3
    if version == 1 or layer != 1:  # reserved version, or not Layer III
        return 0
    bitrate = (_BITRATES_V1 if version == 3 else _BITRATES_V2)[data[2] >> 4]
    rate = _RATES[version][(data[2] >> 2) & 3]
    padding = (data[2] >> 1) & 1
    if not bitrate or not rate:
        return 0
    # Layer III: 144 (MPEG-1, 1152 samples) or 72 (MPEG-2/2.5, 576 samples) x bitrate / rate
    return (144 if version == 3 else 72) * bitrate * 1000 // rate + padding


def encode_pcm16_mono(samples: np.ndarray, sample_rate: int, bitrate_kbps: int) -> bytes:
    """A whole stream at once."""
    _need_lame()
    enc = lameenc.Encoder()
    enc.set_bit_rate(bitrate_kbps)
    enc.set_in_sample_rate(sample_rate)
    enc.set_channels(1)
    enc.set_quality(5)
    out = bytes(enc.encode(np.ascontiguousarray(samples, dtype=np.int16))) + bytes(enc.flush())
    return _without_trailer(out)


def _without_trailer(data: bytes) -> bytes:
    """`data` up to the first byte that does not continue the chain of MPEG audio frames:
    lameenc ends a stream with bytes that are no frame (its `LAME4.0UU...` block)."""
    pos = 0
    while pos < len(data):
        n = _frame_length(data[pos:])
        if not n:
            break
        pos += n
    return data[:pos]
