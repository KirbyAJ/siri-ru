"""AAC-LC in ADTS for the speech server, through FFmpeg (PyAV)."""

from __future__ import annotations

import io

import numpy as np

try:
    import av
except ImportError:  # pragma: no cover - the CLI works without it, the server's aac does not
    av = None  # type: ignore[assignment]


class AacEncoder:
    """AAC-LC, CBR, mono, as an ADTS stream: the self-delimiting `.aac` form that players,
    browsers and FFmpeg all take without a container.  Fed sentence by sentence: `push`
    returns the frames that are final, `finish` what the encoder held back (its delay)."""

    def __init__(self, sample_rate: int = 24000, bitrate_bps: int = 64000):
        if av is None:
            raise RuntimeError("aac needs the PyAV package: pip install av")
        self.sample_rate = sample_rate
        self._buf = io.BytesIO()
        self._out = av.open(self._buf, mode="w", format="adts")
        self._stream = self._out.add_stream("aac", rate=sample_rate)
        self._stream.cctx.layout = "mono"
        self._stream.cctx.bit_rate = bitrate_bps

    def _frame(self, pcm: np.ndarray) -> "av.AudioFrame":
        pcm = np.ascontiguousarray(pcm, dtype=np.int16)
        frame = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = self.sample_rate
        frame.pts = None
        return frame

    def _drain(self, packets) -> bytes:
        for p in packets:
            self._out.mux(p)
        data = self._buf.getvalue()
        self._buf.seek(0)
        self._buf.truncate(0)
        return data

    def push(self, pcm: np.ndarray) -> bytes:
        """The samples of the text so far -> the bytes that are final so far."""
        if len(pcm) == 0:
            return b""
        return self._drain(self._stream.encode(self._frame(pcm)))

    def finish(self) -> bytes:
        """The end of the text -> what the encoder had held back."""
        data = self._drain(self._stream.encode(None))
        self._out.close()
        return data


def encode_pcm16_mono(samples: np.ndarray, sample_rate: int, bitrate_bps: int) -> bytes:
    """A whole stream at once."""
    enc = AacEncoder(sample_rate, bitrate_bps)
    return enc.push(samples) + enc.finish()
