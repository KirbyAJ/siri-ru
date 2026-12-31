"""How fast the Python engine is: `python python/benches/synthesis.py` (or `make python-bench`).
Plain timing, so that the benchmark needs nothing beyond the engine.  Set `SIRI_RU_RUST=1`
to time the Rust binary on the same text beside it (`target/release/siri-ru`).

Four sentences, so that the batch has something to share.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

from siri_ru import assets, synthesize_chunks, text_to_chunks  # noqa: E402
from siri_ru.voice import SiriVoice  # noqa: E402

TEXT = ("Златая цепь на дубе том. И днём и ночью кот учёный. Всё ходит по цепи кругом. "
        "Идёт направо — песнь заводит, налево — сказку говорит.")


def ms(seconds: float) -> float:
    return seconds * 1000.0


def main() -> None:
    voice = SiriVoice.load(assets.voice_dir())

    # the front-end alone: no model involved (the first call reads the stress dictionary,
    # which is not the front-end's work)
    text_to_chunks(voice, TEXT, False)
    runs = 200
    t = time.perf_counter()
    for _ in range(runs):
        chunks = text_to_chunks(voice, TEXT, False)
    front = (time.perf_counter() - t) / runs

    # the acoustic model alone
    t = time.perf_counter()
    frames = 0
    for chunk in chunks:
        _, dec_len, _ = voice.predict_mel(voice.phone_ids(chunk), 1.0, 1.0)[:3]
        frames += dec_len
    fs2 = time.perf_counter() - t

    # everything: the sentences together (one batch), and each sentence alone; several runs,
    # the shortest one counts
    def together() -> tuple[float, int]:
        best = None
        for _ in range(3):
            t = time.perf_counter()
            pcm = synthesize_chunks(voice, chunks, 1.0, 1.0, 42, 1.0, True)
            took = time.perf_counter() - t
            best = (took, len(pcm)) if best is None or took < best[0] else best
        return best

    def alone() -> tuple[float, int]:
        best = None
        for _ in range(2):
            t = time.perf_counter()
            n = 0
            for chunk in chunks:
                n += len(synthesize_chunks(voice, [chunk], 1.0, 1.0, 42, 1.0, True))
            took = time.perf_counter() - t
            best = (took, n) if best is None or took < best[0] else best
        return best

    seconds = lambda samples: samples / 24000.0
    one, samples = together()
    each, _ = alone()
    print(f"{sum(len(c) for c in chunks)} phonemes in {len(chunks)} chunks, {frames * 10} ms of audio")
    print(f"front-end (text -> phonemes):       {ms(front):7.2f} ms per sentence")
    print(f"FastSpeech2 (phonemes -> mel):      {ms(fs2):7.1f} ms  ({frames * 10.0 / ms(fs2):.1f}x real time)")
    print(f"everything, sentences together:     {ms(one):7.1f} ms  ({ms(one) / (seconds(samples) * 1000.0):.3f} s per s of audio)")
    print(f"everything, one sentence at a time: {ms(each):7.1f} ms  ({ms(each) / (seconds(samples) * 1000.0):.3f} s per s of audio)")
    print(f"{'':36s}({seconds(samples):.2f} s of audio; numpy {__import__('numpy').__version__}, Python {sys.version.split()[0]})")

    rust = REPO / "target" / "release" / "siri-ru"
    if os.environ.get("SIRI_RU_RUST") == "1" and rust.is_file():
        with tempfile.TemporaryDirectory() as dir_:
            for threads in ("1", "6"):
                t = time.perf_counter()
                subprocess.run([str(rust), TEXT, "-o", str(Path(dir_) / "x.wav"), "--threads", threads], cwd=REPO,
                               capture_output=True, check=True)
                took = time.perf_counter() - t
                print(f"Rust engine, --threads {threads:10s}      {ms(took):7.1f} ms  ({took / seconds(samples):.3f} s per s of audio)")


if __name__ == "__main__":
    main()
