"""Speak a text to a WAV file with the library in a few calls.

    python examples/say.py "Привет, мир!" privet.wav
"""

import sys
from pathlib import Path

from siri_ru import assets, synthesize_chunks, text_to_chunks, wav
from siri_ru.voice import SiriVoice


def main() -> None:
    text = sys.argv[1] if len(sys.argv) > 1 else "Привет, мир!"
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "result.wav")
    voice = SiriVoice.load(assets.voice_dir())
    chunks = text_to_chunks(voice, text, False)
    pcm = synthesize_chunks(voice, chunks, 1.0, 1.0, 42, 1.0, True)
    wav.write_pcm16_mono(out, 24000, pcm)
    print(f"Wrote {out} ({len(pcm) / 24000:.2f}s)")


if __name__ == "__main__":
    main()
