"""The voice: Siri's Russian voice (Yelena), loaded from its directory and spoken.

`SiriVoice.load` reads the directory, `text_to_chunks` turns text into the voice's
phonemes, and `synthesize_chunks` / `stream_chunks` turn those into 24 kHz PCM.

The sentences of a text are vocoded together, every sentence one row of the same tensors
(`espresso.EspressoWaveRnn.vocode_batch`): the step of the WaveRNN is a few dozen numpy
calls on small arrays, and their cost is paid once for all the sentences.  Every sentence
is independent of the others - its own Mel spectrogram, its own seed - so the audio is the
same however many sentences are made with it (the Rust engine gets the same out of a thread
per sentence, which the Python interpreter's lock does not allow).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from . import espresso, g2p_ru

f32 = np.float32
ESPRESSO_WRNN_NET = "wavernn_h448_s0.0_fp32.sub2.gumbel.16.espresso.net"
ESPRESSO_WRNN_WEIGHTS = "wavernn_h448_s0.0_fp32.sub2.gumbel.16.espresso.weights"
_MASK64 = 0xFFFFFFFFFFFFFFFF


class SiriVoice:
    """The voice: the phoneme symbols and their token IDs (`symmap.json`), the acoustic model
    and the vocoder, and the voice's name as `Info.plist` has it."""

    def __init__(self, phone_map: dict[str, int], fs2: espresso.EspressoFastSpeech2, vocoder: espresso.EspressoWaveRnn, name: str):
        self.phone_map = phone_map
        self.fs2 = fs2
        self.vocoder = vocoder
        self.name = name

    @classmethod
    def load(cls, voice_dir: Path) -> "SiriVoice":
        """Loads the voice directory, Siri's ru-RU voice copied by hand from
        `/System/Library/AssetsV2/com_apple_MobileAsset_UAF_Siri_TextToSpeech/`."""
        voice_dir = Path(voice_dir)
        phone_map = load_phone_map(voice_dir)
        if not (voice_dir / "fastspeech2" / "encoder" / "model.espresso.net").is_file():
            raise FileNotFoundError(f"{str(voice_dir)!r} is not an Espresso voice directory (needs fastspeech2/ and the WaveRNN .espresso.* files)")
        fs2 = espresso.EspressoFastSpeech2.load(voice_dir / "fastspeech2")
        vocoder = espresso.EspressoWaveRnn.load(voice_dir / ESPRESSO_WRNN_NET, voice_dir / ESPRESSO_WRNN_WEIGHTS)
        # Display name from Info.plist (MobileAssetProperties)
        name = voice_dir.name if voice_dir.name else "voice"
        try:
            plist = (voice_dir / "Info.plist").read_text(encoding="utf-8")
        except OSError:
            plist = ""
        n = plist_get(plist, "Name") or plist_get(plist, "CFBundleName")
        if n:
            name = n
        return cls(phone_map, fs2, vocoder, name)

    # -- the pieces of one sentence ------------------------------------------------

    def phone_ids(self, phones: list[str]) -> list[int]:
        """Phoneme symbols -> their token IDs in this voice."""
        ids = []
        for p in phones:
            if p not in self.phone_map:
                raise ValueError(f"Phoneme '{p}' not in voice phone_map")
            ids.append(self.phone_map[p])
        return ids

    def predict_mel(self, ids, rate: float, pitch: float) -> tuple[np.ndarray, int, np.ndarray, list[int]]:
        """Token IDs -> `[dec_len, 80]` Mel spectrogram, its length in frames, the alignment
        and the shape (the last for `--verbose`)."""
        mel, dec_len, align = self.fs2.infer(ids, rate, pitch)
        return mel, dec_len, align, [1, dec_len, 80]


def load_phone_map(voice_dir: Path) -> dict[str, int]:
    """The phoneme symbols of the voice in `voice_dir` and their token IDs, from `symmap.json`.
    The front-end alone needs nothing else of the voice."""
    symmap = Path(voice_dir) / "symmap.json"
    try:
        text = symmap.read_text(encoding="utf-8")
    except OSError as e:
        raise RuntimeError(f"Failed to read {str(symmap)!r}: {e}") from None
    try:
        m = json.loads(text)
    except ValueError as e:
        raise RuntimeError(f"Bad phone map in {str(symmap)!r}: {e}") from None
    if not isinstance(m, dict):
        raise RuntimeError(f"Bad phone map in {str(symmap)!r}: symmap.json is not a JSON object")
    out = {k: int(v) for k, v in m.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    if not out:
        raise RuntimeError(f"Bad phone map in {str(symmap)!r}: symmap.json holds no phoneme symbol")
    return out


def plist_get(plist: str, key: str) -> str | None:
    """Minimal `<key>value</key>` extractor for the voice Info.plist."""
    open_ = f"<key>{key}</key>"
    idx = plist.find(open_)
    if idx < 0:
        return None
    rest = plist[idx + len(open_):]
    start = rest.find(">")
    if start < 0:
        return None
    start += 1
    end = rest[start:].find("<")
    if end < 0:
        return None
    return rest[start:start + end].strip()


def trim_silence(mel: np.ndarray, dec_len: int) -> tuple[int, int] | None:
    """Apple's `TacotronAlignment::trim_silences`, measured against the length of Apple's own
    output: the leading pause is cut tightly (frames more than 6.3 dB below the loudest frame),
    while at the end the natural decay is kept until it reaches the silence floor.
    Returns the `(start, end)` mel-frame range to keep (end exclusive).  The caller vocodes
    the FULL mel and cuts the audio afterwards, so the vocoder is primed by the pause frames
    and every phrase begins with a natural onset instead of a cold start."""
    lead_db, tail_db = f32(6.3), f32(3.0)
    frames = mel[:dec_len]
    energy = f32(10.0) * np.log10((frames * frames).sum(axis=1) / f32(80.0) + f32(1e-12))
    peak = energy.max()
    floor = np.sort(energy)[len(energy) // 10]
    above = np.flatnonzero(energy > peak - lead_db)
    if not len(above):
        return None
    first = int(above[0])
    below = np.flatnonzero(energy > floor + tail_db)
    if not len(below):
        return None
    last = int(below[-1])
    end = min(max(last + 1, first + 1), dec_len)
    if end > first and (first > 0 or end < dec_len):
        return first, end
    return None


def fade_edges(pcm: np.ndarray, n: int) -> np.ndarray:
    """Raised-cosine fade-in/out (4 ms) so a trimmed chunk cannot click against the
    neighbouring inter-sentence silence, whatever the samples at the cut are."""
    n = min(n, len(pcm) // 2)
    out = pcm.copy()
    i = np.arange(n, dtype=f32)
    g = f32(0.5) * (f32(1.0) - np.cos(f32(np.pi) * i / f32(n)))
    out[:n] = (out[:n].astype(f32) * g).astype(np.int16)
    out[len(out) - n:] = (out[len(out) - n:].astype(f32) * g[::-1]).astype(np.int16)
    return out


def _cut_silence(full: np.ndarray, mel: np.ndarray, dec_len: int, trim: bool, verbose: bool) -> np.ndarray:
    """The silent edges Apple's own output does not have either."""
    kept = trim_silence(mel, dec_len) if trim else None
    if kept is None:
        return full
    a, b = kept
    if verbose:
        print(f"  trimmed silence: kept mel frames {a}..{b} of {dec_len}", file=sys.stderr)
    return fade_edges(full[a * espresso._FRAME_SIZE:b * espresso._FRAME_SIZE], 96)


# ----------------------------------------------------------------------------
# Text -> PCM, shared by the one-shot command line and the server
# ----------------------------------------------------------------------------

def text_to_chunks(voice: SiriVoice, text: str, raw_phonemes: bool = False) -> list[list[str]]:
    """Text -> phoneme chunks through the voice's own front-end.  `raw_phonemes` means the
    input already is space-separated phoneme symbols."""
    if not raw_phonemes:
        return g2p_ru.text_to_chunks(text, voice.phone_map)
    out: list[str] = []
    for tok in text.split():
        if tok not in voice.phone_map:
            raise ValueError(f"Unknown phoneme symbol '{tok}'")
        out.append(tok)
    if not out or out[-1] != "~":
        out.append("~")
    return [out]


PAUSE_AFTER_SENTENCE = 24000 * 200 // 1000
PAUSE_AFTER_CLAUSE = 24000 * 170 // 1000


def pause_after(chunk: list[str]) -> int:
    """The silence that follows a chunk: it ends with `.`, `!` or `?`, or with the clause mark
    at which a sentence too long for the acoustic model was cut."""
    for p in reversed(chunk):
        if p == "~":
            continue
        if p in (".", "!", "?"):
            return PAUSE_AFTER_SENTENCE
        if p in (",", ":", ";"):
            return PAUSE_AFTER_CLAUSE
        break
    return 0


def _durations(align: np.ndarray) -> list[int]:
    return [int(a) for a in np.diff(align, prepend=0)]


def _make_all(voice: SiriVoice, chunks: list[list[str]], rate: float, pitch: float, seed: int, temp: float,
              trim: bool, verbose: bool, on_done=None) -> list[np.ndarray]:
    """Every chunk's samples: the Mel spectrogram of each (which tells how long each one is),
    then the vocoder on all of them at once.  `on_done(i, pcm)` gets a chunk's samples as
    soon as they are made."""
    t0 = time.perf_counter()
    mels = []
    for ci, chunk in enumerate(chunks):
        ids = voice.phone_ids(chunk)
        mel, dec_len, align, shape = voice.predict_mel(ids, rate, pitch)
        mels.append((mel, dec_len, align, shape))
        if verbose:
            durs = _durations(align)
            print(f"  phonemes ({len(chunk)}): {' '.join(chunk)}", file=sys.stderr)
            print(f"  token IDs: {ids}", file=sys.stderr)
            total = sum(durs)
            more = f", {dec_len} after trimming silence" if total != dec_len else ""
            print(f"  durations (10ms frames): {durs} (total={total}{more})", file=sys.stderr)
    t_fs2 = time.perf_counter() - t0
    seeds = [(seed + ci) & _MASK64 for ci in range(len(chunks))]
    made: list[np.ndarray | None] = [None] * len(chunks)
    t1 = time.perf_counter()

    def done(i: int, pcm: np.ndarray) -> None:
        made[i] = pcm
        if on_done is not None:
            on_done(i, pcm)

    results = voice.vocoder.vocode_batch([m[0] for m in mels], seeds, temp, on_done=done)
    for i, pcm in enumerate(results):
        if made[i] is None:
            made[i] = pcm
    out = []
    for i, pcm in enumerate(made):
        mel, dec_len, _, shape = mels[i]
        if verbose:
            print(f"  mel shape: {shape}, FastSpeech2 + WaveRNN: {(time.perf_counter() - t0) * 1000:.1f}ms ({len(pcm) / 24000:.2f}s audio)",
                  file=sys.stderr)
        out.append(_cut_silence(pcm, mel, dec_len, trim, verbose))
    if verbose:
        n = sum(m[1] for m in mels)
        print(f"Synthesized {len(chunks)} chunks in {(time.perf_counter() - t0) * 1000:.0f}ms "
              f"(FastSpeech2 {t_fs2 * 1000:.0f}ms, WaveRNN {(time.perf_counter() - t1) * 1000:.0f}ms, {n} frames)",
              file=sys.stderr)
    return out


def synthesize_chunks(voice: SiriVoice, chunks: list[list[str]], rate: float, pitch: float, seed: int, temp: float,
                      trim: bool = True, verbose: bool = False) -> np.ndarray:
    """Phoneme chunks -> one 24 kHz PCM stream (int16).  Sentences are separated by silence
    as in Apple's own output (`pause_after`), and every chunk is vocoded with its own seed
    offset.  The chunks are made at once, every one independent of the others, so the result
    is the same however the text was split."""
    made = _make_all(voice, chunks, rate, pitch, seed, temp, trim, verbose)
    parts: list[np.ndarray] = []
    for ci, pcm in enumerate(made):
        if ci > 0:
            parts.append(np.zeros(pause_after(chunks[ci - 1]), dtype=np.int16))
        parts.append(pcm)
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)


def stream_chunks(voice: SiriVoice, chunks: list[list[str]], rate: float, pitch: float, seed: int, temp: float,
                  trim: bool, emit, stop=None) -> None:
    """Phoneme chunks -> PCM handed to `emit` sentence by sentence, each as soon as it is made,
    with the silence of `synthesize_chunks` in front of every sentence but the first.
    The sentences leave in the order of the text; a sentence is never cut, so the audio is
    the one `synthesize_chunks` returns, only on the way instead of all at once.  `emit`
    refusing (raising) stops the work; so does `stop()` returning True, asked after every
    frame of the vocoder (a client that stopped reading is let go at once)."""
    made: dict[int, np.ndarray] = {}
    state = {"next": 0}

    def flush() -> None:
        # the sentences leave in the order of the text: one that is made waits for the
        # ones before it
        while state["next"] in made:
            ci = state["next"]
            pcm = made.pop(ci)
            if ci > 0:
                emit(np.zeros(pause_after(chunks[ci - 1]), dtype=np.int16))
            emit(pcm)
            state["next"] += 1

    # the Mel spectrograms first (they are quick), then the vocoder, a sentence's silent
    # edges cut as soon as it is complete
    mels = []
    for chunk in chunks:
        mel, dec_len, align, shape = voice.predict_mel(voice.phone_ids(chunk), rate, pitch)
        mels.append((mel, dec_len, align, shape))
    seeds = [(seed + ci) & _MASK64 for ci in range(len(chunks))]

    def on_done(i: int, pcm: np.ndarray) -> None:
        mel, dec_len, _, _ = mels[i]
        made[i] = _cut_silence(pcm, mel, dec_len, trim, False)
        flush()

    voice.vocoder.vocode_batch([m[0] for m in mels], seeds, temp, on_done=on_done, stop=stop)
    flush()
