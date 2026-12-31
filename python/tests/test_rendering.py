"""The engine against Apple's own rendering of the Russian text (`tests/data/original.wav`,
made with `say`) and against itself.  These tests render audio: about half a minute in all."""

import unittest
from pathlib import Path

import numpy as np

from siri_ru import assets, synthesize_chunks, text_to_chunks, voice as V
from siri_ru.voice import SiriVoice

REPO = Path(__file__).resolve().parents[2]
PHRASE = "Привет, мир! И днём и ночью кот учёный."
_CACHE: dict = {}


def voice() -> SiriVoice:
    if "voice" not in _CACHE:
        _CACHE["voice"] = SiriVoice.load(assets.voice_dir())
    return _CACHE["voice"]


def render(text: str) -> np.ndarray:
    if text not in _CACHE:
        chunks = text_to_chunks(voice(), text, False)
        _CACHE[text] = synthesize_chunks(voice(), chunks, 1.0, 1.0, 42, 1.0, True)
    return _CACHE[text]


def phrase() -> np.ndarray:
    return render(PHRASE)


class Rendering(unittest.TestCase):
    def test_the_same_text_gives_the_same_samples(self):
        chunks = text_to_chunks(voice(), PHRASE, False)
        self.assertTrue(np.array_equal(phrase(), synthesize_chunks(voice(), chunks, 1.0, 1.0, 42, 1.0, True)))

    def test_the_stream_is_the_whole_audio(self):
        chunks = text_to_chunks(voice(), PHRASE, False)
        pieces = []
        V.stream_chunks(voice(), chunks, 1.0, 1.0, 42, 1.0, True, pieces.append)
        self.assertGreater(len(pieces), 2, "a piece per sentence, and the silence between them")
        self.assertTrue(np.array_equal(phrase(), np.concatenate(pieces)))

    def test_a_sentence_does_not_depend_on_the_sentences_it_is_made_with(self):
        # every row of the batch is the same whatever other rows there are (two or five)
        chunks = text_to_chunks(voice(), PHRASE, False)
        two = V._make_all(voice(), chunks, 1.0, 1.0, 42, 1.0, True, False)
        five = V._make_all(voice(), chunks + chunks[:1] * 3, 1.0, 1.0, 42, 1.0, True, False)
        self.assertTrue(np.array_equal(two[1], five[1]))
        self.assertTrue(np.array_equal(two[0], five[0]))

    def test_the_audio_is_a_second_give_or_take(self):
        seconds = len(phrase()) / 24000
        self.assertTrue(0.8 <= seconds <= 4.0, f"{seconds} s of audio for {PHRASE!r}")

    def test_no_sample_reaches_full_scale(self):
        self.assertTrue(np.all(np.abs(phrase()) < 32000), "a sample at full scale")
        self.assertTrue(np.any(np.abs(phrase()) > 8000), "the phrase is not silent")

    def test_the_seed_and_the_temperature_decide_the_samples(self):
        chunks = text_to_chunks(voice(), PHRASE, False)
        other = synthesize_chunks(voice(), chunks, 1.0, 1.0, 7, 1.0, True)
        self.assertFalse(np.array_equal(phrase(), other))
        greedy = synthesize_chunks(voice(), chunks, 1.0, 1.0, 42, 0.0, True)
        self.assertEqual(len(greedy), len(phrase()), "greedy sampling keeps the length")
        again = synthesize_chunks(voice(), chunks, 1.0, 1.0, 42, 0.0, True)
        self.assertTrue(np.array_equal(greedy, again))


def read_wav(bytes_: bytes) -> tuple[int, np.ndarray]:
    from siri_ru import wav
    return wav.decode_pcm16_mono(bytes_)


def pauses(pcm: np.ndarray):
    """Speech runs separated by silence: a 10 ms piece is silent when it is 45 dB below the
    loudest one."""
    n = 240
    m = (len(pcm) // n) * n
    frames = pcm[:m].astype(np.float64).reshape(-1, n) / 32768.0
    energy = 10.0 * np.log10((frames ** 2).mean(axis=1) + 1e-12)
    peak = energy.max()
    floor = peak - 45.0
    above = energy > floor
    # a gap shorter than 120 ms is a stop consonant, a run shorter than 30 ms is nothing
    merged: list[list[int]] = []
    for i, a in enumerate(above):
        if a:
            if merged and i - merged[-1][1] < 12:
                merged[-1][1] = i + 1
            else:
                merged.append([i, i + 1])
    runs = [(a, b) for a, b in merged if b - a >= 3]
    return len(runs), (len(energy) - sum(b - a for a, b in runs)) * 0.010


class ApplesSay(unittest.TestCase):
    """`assets/texts/russian.txt` against `say`'s own recording of it: the Rust engine's
    `tests/rendering.rs` holds the same bars."""

    @classmethod
    def setUpClass(cls):
        cls.text = (assets.dir() / "texts" / "russian.txt").read_text(encoding="utf-8")
        cls.ours = render(cls.text)
        rate, cls.theirs = read_wav((REPO / "tests" / "data" / "original.wav").read_bytes())
        assert rate == 24000, "Apple's recording is 24 kHz mono like ours"

    def test_the_text_takes_as_long_as_apples_say(self):
        ours, theirs = len(self.ours), len(self.theirs)
        self.assertLessEqual(abs(ours - theirs), 0.01 * theirs,
                             f"ours {ours} samples, Apple's {theirs}: {100.0 * (ours - theirs) / theirs:+.2f} %")

    def test_the_pauses_are_apples_pauses(self):
        ours, theirs = pauses(self.ours), pauses(self.theirs)
        self.assertLessEqual(abs(ours[1] - theirs[1]), 0.75, f"silence: ours {ours[1]:.2f} s, Apple's {theirs[1]:.2f} s")
        self.assertLessEqual(abs(ours[0] - theirs[0]), 4, f"speech segments: ours {ours[0]}, Apple's {theirs[0]}")

    def test_no_sample_reaches_full_scale_over_a_whole_text(self):
        self.assertTrue(np.all(np.abs(self.ours) < 32000), "a sample at full scale")


if __name__ == "__main__":
    unittest.main()
