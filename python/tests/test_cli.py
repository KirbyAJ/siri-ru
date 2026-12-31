"""The command line: `python -m siri_ru`.  The Rust engine's `tests/cli.rs`."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def siri_ru(cwd: Path, *args, stdin=None):
    return subprocess.run([sys.executable, "-m", "siri_ru", *args], cwd=cwd, input=stdin, capture_output=True)


def said(out) -> str:
    return out.stdout.decode("utf-8", "replace") + out.stderr.decode("utf-8", "replace")


class CommandLine(unittest.TestCase):
    def test_help_is_printed_and_exits_well(self):
        for arg in ("-h", "--help"):
            out = siri_ru(REPO, arg)
            self.assertTrue(out.returncode == 0, said(out))
            for expected in ["USAGE:", "--bind <HOST>", "--port <PORT>", "assets/", "stress-ru-overrides.txt"]:
                self.assertIn(expected, said(out), f"--help does not mention {expected}")

    def test_the_voice_options_are_gone(self):
        for arg in ("--voice", "--lang", "-f"):
            out = siri_ru(REPO, arg, "female", "Привет")
            self.assertNotEqual(out.returncode, 0, f"{arg} is still accepted")
            self.assertIn(f"Unknown option '{arg}'", said(out))

    def test_the_rust_thread_options_are_gone(self):
        for arg in ("--threads", "--split"):
            out = siri_ru(REPO, arg, "2", "Привет")
            self.assertNotEqual(out.returncode, 0, f"{arg} is still accepted")
            self.assertIn(f"Unknown option '{arg}'", said(out))

    def test_frames_print_the_durations_and_make_no_audio(self):
        out = siri_ru(REPO, "--frames", "Златая цепь на дубе том.")
        self.assertTrue(out.returncode == 0, said(out))
        text = said(out)
        self.assertIn("chunk 1/1 (25 phones): z l ^ t a I # c E P # n ^ # d u B $ # t o m # . ~", text)
        self.assertIn("durations (10ms frames): [", text)
        self.assertIn("total frames:", text)

    def test_a_missing_hard_e_list_is_an_error(self):
        # the list comes with siri-ru, like the stress overrides: an assets directory without
        # it is not complete (the voice is linked, it is the same files)
        with tempfile.TemporaryDirectory() as dir_:
            assets = Path(dir_) / "assets"
            assets.mkdir()
            os.symlink(REPO / "assets" / "voice", assets / "voice")
            shutil.copy(REPO / "assets" / "stress-ru-overrides.txt", assets / "stress-ru-overrides.txt")
            env_assets = os.environ.pop("SIRI_RU_ASSETS", None)
            try:
                out = siri_ru(Path(dir_), "--frames", "Привет")
            finally:
                if env_assets is not None:
                    os.environ["SIRI_RU_ASSETS"] = env_assets
            self.assertNotEqual(out.returncode, 0, said(out))
            self.assertIn("hard-e-ru.txt is missing from the assets", said(out))

    def test_a_missing_assets_directory_is_an_error(self):
        with tempfile.TemporaryDirectory() as dir_:
            env_assets = os.environ.pop("SIRI_RU_ASSETS", None)
            try:
                out = siri_ru(Path(dir_), "--frames", "Привет")
            finally:
                if env_assets is not None:
                    os.environ["SIRI_RU_ASSETS"] = env_assets
            self.assertNotEqual(out.returncode, 0)
            self.assertIn("assets directory not found", said(out))

    def test_the_default_port_is_9000(self):
        out = siri_ru(REPO, "--help")
        self.assertIn("Server port (default: 9000)", said(out))

    def test_a_text_becomes_a_wav_file(self):
        out = siri_ru(REPO, "--seed", "7", "-o", "target/cli-test.wav", "Привет, мир!")
        self.assertTrue(out.returncode == 0, said(out))
        self.assertIn('Wrote "target/cli-test.wav" (0.78s, 18720 samples', said(out))
        data = (REPO / "target" / "cli-test.wav").read_bytes()
        self.assertEqual(data[:4], b"RIFF", "a RIFF file")
        self.assertEqual(data[24:28], (24000).to_bytes(4, "little"), "24 kHz")

    def test_stdin_and_input_file(self):
        out = siri_ru(REPO, "--frames", stdin="Златая цепь на дубе том.".encode())
        self.assertTrue(out.returncode == 0, said(out))
        self.assertIn("chunk 1/1 (25 phones)", said(out))
        with tempfile.TemporaryDirectory() as dir_:
            path = Path(dir_) / "text.txt"
            path.write_text("Привет, мир!", encoding="utf-8")
            out = siri_ru(REPO, "--frames", "-i", str(path))
            self.assertTrue(out.returncode == 0, said(out))
            self.assertIn("chunk 1/1 (15 phones)", said(out))

    def test_raw_phonemes(self):
        out = siri_ru(REPO, "--phonemes", "--frames", "p R $ V e t")
        self.assertTrue(out.returncode == 0, said(out))
        self.assertIn("chunk 1/1 (7 phones): p R $ V e t ~", said(out))  # the `~` is appended
        out = siri_ru(REPO, "--phonemes", "--frames", "nope")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("Unknown phoneme symbol 'nope'", said(out))


if __name__ == "__main__":
    unittest.main()
