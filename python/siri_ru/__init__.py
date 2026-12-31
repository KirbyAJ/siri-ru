"""siri-ru: Russian TTS in Python (numpy), running Apple's Siri voice for Russian (Yelena)
without Apple APIs: the Espresso FastSpeech2 + Subscale-2 WaveRNN assets of the voice
(`.espresso.net` + `.espresso.weights`).  `python -m siri_ru` speaks on the command line,
and with `--bind HOST` it is an OpenAI-compatible speech server (FastAPI).

The library in a few calls: `assets.voice_dir` says where the voice is, `SiriVoice.load`
reads it, `text_to_chunks` turns text into its phonemes and `synthesize_chunks` into 24 kHz
PCM, which `wav.encode_pcm16_mono` turns into a WAV file.  `server.serve` is the speech
server and `cli.run` the command line.

The Rust engine (`src/`) and this one read the same graphs and weights with the same
rules; see `espresso` for what is identical and what differs by rounding.
"""

import os as _os

# numpy's BLAS on several threads makes the engine's small matrix products slower (three
# times on OpenBLAS, which numpy's Windows and Linux wheels carry) and its results depend
# on the number of threads; one thread is the fastest and gives the same samples on any
# machine.  Set before numpy is imported; a variable that is set already is left alone.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_name, "1")

from . import assets, e_to_yo, espresso, g2p_en, g2p_ru, hard_e, stress_dict, voice, wav
from .voice import SiriVoice, stream_chunks, synthesize_chunks, text_to_chunks

__version__ = "0.2.0"

__all__ = ["assets", "e_to_yo", "espresso", "g2p_en", "g2p_ru", "hard_e", "stress_dict", "voice", "wav",
           "SiriVoice", "stream_chunks", "synthesize_chunks", "text_to_chunks", "__version__"]
