"""The Python engine against the Rust engine (`target/release/siri-ru`): the same phonemes
and durations, the same lengths, the same rendering, and the vocoder's step held against
the Rust engine's own codes.  Skipped when the Rust binary is not built; the whole-text
comparisons need `SIRI_RU_PARITY=1` (they render minutes of audio on both engines)."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from siri_ru import assets, wav
from siri_ru.voice import SiriVoice, text_to_chunks

REPO = Path(__file__).resolve().parents[2]
RUST = REPO / "target" / "release" / "siri-ru"
FULL = os.environ.get("SIRI_RU_PARITY") == "1"
TEXTS = [REPO / "assets" / "texts" / "russian.txt", REPO / "assets" / "texts" / "russian-with-english-words.txt",
         Path(__file__).parent / "data" / "generated.txt"]
_CACHE: dict = {}


def rust(*args, text: str | None = None) -> subprocess.CompletedProcess:
    r = subprocess.run([str(RUST), *args], cwd=REPO, input=None if text is None else text.encode("utf-8"), capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf-8", "replace"))
    return r


def python(*args, text: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "siri_ru", *args], cwd=REPO, input=None if text is None else text.encode("utf-8"),
                          capture_output=True)


def voice() -> SiriVoice:
    if "voice" not in _CACHE:
        _CACHE["voice"] = SiriVoice.load(assets.voice_dir())
    return _CACHE["voice"]


def rust_samples(path: Path) -> np.ndarray:
    return wav.decode_pcm16_mono(path.read_bytes())[1]


def python_samples(path: Path) -> np.ndarray:
    return wav.decode_pcm16_mono(path.read_bytes())[1]


def envelope(pcm: np.ndarray) -> np.ndarray:
    m = (len(pcm) // 240) * 240
    return np.sqrt((pcm[:m].astype(np.float64).reshape(-1, 240) ** 2).mean(axis=1))


def assert_same_rendering(case: unittest.TestCase, ours: np.ndarray, theirs: np.ndarray, what: str) -> None:
    case.assertEqual(len(ours), len(theirs), f"{what}: the length is the Rust engine's")
    corr = float(np.corrcoef(envelope(ours), envelope(theirs))[0, 1])
    case.assertGreaterEqual(corr, 0.95, f"{what}: the 10 ms envelopes agree ({corr:.3f})")


@unittest.skipUnless(RUST.is_file(), "the Rust engine (target/release/siri-ru) is not built")
class SameDurationsAsTheRustEngine(unittest.TestCase):
    """`--frames` on both engines: the phonemes and the predicted durations, text for text."""

    def test_the_texts_of_the_repository(self):
        for path in TEXTS:
            r, p = rust("--frames", "-i", str(path)), python("--frames", "-i", str(path))
            self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace"))
            self.assertEqual(r.stderr, p.stderr, str(path))


@unittest.skipUnless(RUST.is_file(), "the Rust engine (target/release/siri-ru) is not built")
class SameAudioAsTheRustEngine(unittest.TestCase):
    def test_a_short_phrase(self):
        with tempfile.TemporaryDirectory() as dir_:
            a, b = Path(dir_) / "rust.wav", Path(dir_) / "py.wav"
            rust("--seed", "7", "-o", str(a), "Привет, мир!")
            p = python("--seed", "7", "-o", str(b), "Привет, мир!")
            self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace"))
            assert_same_rendering(self, python_samples(b), rust_samples(a), "Привет, мир!")

    @unittest.skipUnless(FULL, "renders the whole texts on both engines: SIRI_RU_PARITY=1")
    def test_the_whole_texts(self):
        with tempfile.TemporaryDirectory() as dir_:
            for path in TEXTS:
                a, b = Path(dir_) / "rust.wav", Path(dir_) / "py.wav"
                rust("--threads", "6", "-i", str(path), "-o", str(a))
                p = python("-i", str(path), "-o", str(b))
                self.assertEqual(p.returncode, 0, p.stderr.decode("utf-8", "replace"))
                assert_same_rendering(self, python_samples(b), rust_samples(a), str(path))


@unittest.skipUnless(RUST.is_file(), "the Rust engine (target/release/siri-ru) is not built")
class TheStepReproducesTheRustEnginesCodes(unittest.TestCase):
    """The Rust engine's codes, fed back step by step, are what this engine's step predicts
    (greedy): the two engines' arithmetic differs by rounding only."""

    def test_teacher_forcing(self):
        text = TEXTS[0].read_text(encoding="utf-8")
        chunks = text_to_chunks(voice(), text, False)
        ci = len(chunks) - 1  # the short last sentence
        chunk = " ".join(chunks[ci])
        with tempfile.TemporaryDirectory() as dir_:
            a = Path(dir_) / "rust.wav"
            rust("--phonemes", chunk, "--no-trim", "--seed", str(42 + ci), "--temp", "0", "--threads", "1", "-o", str(a))
            theirs = rust_samples(a)
        mel, dec_len, _ = voice().fs2.infer(voice().phone_ids(chunks[ci]), 1.0, 1.0)
        self.assertEqual(dec_len * 240, len(theirs), "the Rust engine's length is the predicted one")
        # the codes the Rust engine emitted, from its samples: u[n] = y[n] - 0.86 y[n-1]
        voc = voice().vocoder
        lut = voc.mu_law(np.arange(256, dtype=np.int16).reshape(256, 1).repeat(2, axis=1))[:, 0]
        y = theirs.astype(np.float32) / np.float32(32767.0)
        u = np.empty_like(y)
        u[0] = y[0]
        u[1:] = y[1:] - np.float32(0.86) * y[:-1]
        codes = np.abs(u[:, None] - lut[None, :]).argmin(axis=1).reshape(-1, 2)
        rebuilt = voc.to_pcm(codes)
        self.assertGreater(np.mean(rebuilt == theirs), 0.999, "the codes round-trip to the Rust engine's samples")
        voc.vocode(mel, 42 + ci, 0.0, forced=codes)
        agree = np.mean(voc.last_predictions[0] == codes)
        self.assertGreaterEqual(agree, 0.99, f"{agree * 100:.2f} % of the steps predict the Rust engine's code")


if __name__ == "__main__":
    unittest.main()
