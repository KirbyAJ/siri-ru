"""The command line: the options, and what `python -m siri_ru` (or the `siri-ru` script of a
venv) does with them.

The same options as the Rust binary, except for `--threads` and `--split`: the Python engine
has no thread pool (the interpreter's lock would only serialize it), it makes the sentences
of a text together in one batch instead, which is what they were for.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

from . import assets, e_to_yo, hard_e, stress_dict, voice, wav

USAGE = "\n".join([
    "siri-ru - Russian TTS in Python (numpy): Apple's Siri neural voice (FastSpeech2 + WaveRNN)",
    "",
    "          USAGE:",
    "  python -m siri_ru [OPTIONS] <text...>",
    "  echo \"Привет, мир\" | python -m siri_ru [OPTIONS]",
    "  python -m siri_ru --bind <host> [--port <port>]   # speech server, see below",
    "  (in a venv the script is `siri-ru` instead of `python -m siri_ru`)",
    "",
    "          FILES:",
    "  The voice is Siri's Russian voice (Yelena), in `assets/` next to the package, next to the",
    "  Python that runs it (a venv with `assets/` beside its `bin/`), or in the working",
    "  directory, with the stress files and hard-e-ru.txt; README.md says what is in there.",
    "  `$SIRI_RU_ASSETS` names the directory.",
    "",
    "          OPTIONS:",
    "  -o, --output <path>   Output WAV file, 24 kHz 16-bit mono PCM (default: result.wav)",
    "  -i, --input-file <path>",
    "                        Read input text from file instead of command-line args",
    "  --rate <f32>          Speech rate multiplier (default: 1.0)",
    "  --pitch <f32>         Pitch scale multiplier (default: 1.0)",
    "  --phonemes            Input is raw space-separated phoneme symbols of the voice",
    "  --seed <u64>          Deterministic RNG seed for WaveRNN sampling (default: 42)",
    "  --temp <f32>          WaveRNN sampling temperature (default: 1.0; 0 = greedy)",
    "  --frames              Dry run: only print predicted phoneme durations (no audio)",
    "  --no-trim             Keep the leading/trailing pause the acoustic model predicts",
    "                        (by default silent edge frames are trimmed, as Apple's TTS does)",
    "  OPENBLAS_NUM_THREADS  The BLAS (numpy's matrix routines) is kept to one thread unless",
    "                        this says otherwise: with several, the engine's small matrices",
    "                        take three times longer on OpenBLAS (numpy's Windows and Linux",
    "                        wheels)",
    "",
    "          OPENAI-COMPATIBLE SPEECH SERVER:",
    "  --bind <HOST>         Serve instead of speak.  No default: the server only runs when",
    "                        this is given (e.g. --bind 0.0.0.0).  The voice is loaded once",
    "                        and every request is spoken with it:",
    "                          POST /v1/audio/speech",
    "                          {\"model\": \"tts-1\", \"input\": \"Привет, как дела?\",",
    "                           \"voice\": \"alloy\", \"speed\": 1.0,",
    "                           \"response_format\": \"aac\"}",
    "                        \"model\" and \"voice\" are ignored: the `voice` directory speaks.",
    "                        \"speed\" (0.25..4.0) overrides --rate.",
    "                        \"response_format\" is mp3 (the default) | aac | wav | pcm.",
    "                        \"stream\": true sends the audio sentence by sentence, as",
    "                        each is made (mp3, aac, pcm); otherwise the whole file comes.",
    "                        The Authorization header is accepted and ignored.",
    "  --port <PORT>         Server port (default: 9000)",
    "  --workers <N>         Server processes that answer requests (default: 1).  Every",
    "                        process loads the voice and speaks on its own, so requests that",
    "                        arrive together are spoken together on N cores",
    "",
    "  -v, --verbose         Print phonemes, durations, tensor shapes, and timing",
    "  -h, --help            Show this help message",
    "  --debug-io <encoder|decoder>",
    "                        Developer aid: read binary tensors from stdin, write them to",
    "                        stdout (for cross-checks against Apple's own runtime and the",
    "                        Rust engine, which has the same option)",
    "",
    "          TEXT:",
    "  A line break reads as a space, as Apple's `say` reads it: a sentence ends at '.', '!'",
    "  or '?' only.  Russian stress comes from stress-ru-overrides.txt, which is yours to",
    "  edit, and then from stress-ru.txt (3.2 million word forms, see README.md), both next",
    "  to the package or in the working directory; without the latter only suffix rules",
    "  guess.  Mark exceptions yourself with '+' after the stressed vowel (молоко+) or",
    "  with U+0301; ё is always stressed.  The е of words like моде́ль and се́кс is said as э",
    "  (модэль, сэкс), as listed in hard-e-ru.txt, which is yours to edit as well; in other",
    "  words the consonant before е is soft.  The е of надежный, пошел, поет, written by",
    "  language models where ё belongs, is said as ё: the stress dictionary tells which е",
    "  that is, and e-to-yo-ru-overrides.txt, yours to edit too, keeps the words that",
    "  stay as written (все, осел) and forces the words and stems the rule misses.",
    "  Digits are read as Russian numerals; words in",
    "  Latin letters are said in English with a Russian accent (Привет Hello), except",
    "  names Russians have their own word for (iPhone -> айфон, Windows -> виндовс).",
    "",
    "          EXAMPLES:",
    "  python -m siri_ru \"Привет, мир!\"              # Russian (Yelena)",
    "  python -m siri_ru -o privet.wav \"Как дела?\"",
    "",
    "  python -m siri_ru --bind 0.0.0.0      # TTS server on port 9000",
    "  curl localhost:9000/v1/audio/speech -H \"Content-Type: application/json\" \\",
    "       -d '{\"model\":\"tts-1\",\"input\":\"Привет\",\"voice\":\"alloy\",\\",
    "            \"response_format\":\"aac\"}' --output reply.aac",
])


class CliError(Exception):
    """What `run` refuses, as the Rust binary's `Err(String)`."""


def print_usage() -> None:
    print(USAGE, file=sys.stderr)


def _dbg(path) -> str:
    """A path the way the Rust binary prints it (`{:?}`): quoted."""
    return '"' + str(path) + '"'


def _parse_f32(s: str, what: str) -> float:
    try:
        v = float(s)
    except ValueError:
        raise CliError(f"Invalid float for {what}") from None
    return float(np.float32(v)) if np.isfinite(v) else v


def _parse_u64(s: str, what: str) -> int:
    if not s.isdigit() or not s.isascii() or int(s) > 0xFFFFFFFFFFFFFFFF:
        raise CliError(f"Invalid integer for {what}")
    return int(s)


def run(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    out_path = Path("result.wav")
    input_file: Path | None = None
    rate, pitch = 1.0, 1.0
    raw_phonemes = False
    seed = 42
    temp = 1.0
    verbose = False
    trim = True
    dry_run = False
    debug_io: str | None = None
    # Server mode is off unless --bind is given; --port only matters then.
    bind: str | None = None
    port = 9000
    workers = 1
    text_parts: list[str] = []

    def value(opt: str) -> str:
        nonlocal i
        i += 1
        if i >= len(args):
            raise CliError(f"Missing value for {opt}")
        return args[i]

    i = 0
    while i < len(args):
        a = args[i]
        if a in ("-h", "--help"):
            print_usage()
            return
        elif a in ("-o", "--output"):
            out_path = Path(value(a))
        elif a in ("-i", "--input-file"):
            input_file = Path(value(a))
        elif a == "--rate":
            rate = _parse_f32(value(a), "--rate")
        elif a == "--pitch":
            pitch = _parse_f32(value(a), "--pitch")
        elif a == "--seed":
            seed = _parse_u64(value(a), "--seed")
        elif a == "--temp":
            temp = _parse_f32(value(a), "--temp")
        elif a == "--phonemes":
            raw_phonemes = True
        elif a == "--frames":
            dry_run = True
        elif a == "--no-trim":
            trim = False
        elif a == "--bind":
            bind = value(a)
        elif a == "--port":
            try:
                port = int(value(a))
                if not 0 <= port <= 65535:  # 0: the operating system picks a free one
                    raise ValueError
            except ValueError:
                raise CliError("Invalid port for --port (expected 1-65535)") from None
        elif a == "--workers":
            try:
                workers = int(value(a))
                if workers < 1:
                    raise ValueError
            except ValueError:
                raise CliError("Invalid process count for --workers (expected 1 or more)") from None
        elif a == "--debug-io":
            debug_io = value(a)
        elif a in ("-v", "--verbose"):
            verbose = True
        elif a.startswith("-") and len(a) > 1:
            raise CliError(f"Unknown option '{a}'. Use --help for usage.")
        else:
            text_parts.append(a)
        i += 1

    if bind is not None:
        # The server reads its text from requests, never from the command line or stdin.
        if text_parts or input_file is not None:
            raise CliError("--bind starts the speech server: it takes no text and no -i/--input-file.")
        if dry_run or debug_io is not None:
            raise CliError("--frames and --debug-io cannot be combined with --bind.")
        text = ""
    elif input_file is not None:
        try:
            text = input_file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise CliError(f"Failed to read {_dbg(input_file)}: {e}") from None
    elif text_parts:
        text = " ".join(text_parts)
    elif debug_io is not None:
        text = ""  # --debug-io consumes raw binary from stdin later
    else:
        text = sys.stdin.read()

    text = text.strip()
    if not text and debug_io is None and bind is None:
        print_usage()
        raise CliError("No input text provided")

    try:
        voice_dir = assets.voice_dir()
    except FileNotFoundError as e:
        raise CliError(str(e)) from None

    import time
    t_load = time.perf_counter()
    voice_ = voice.SiriVoice.load(voice_dir)
    (overrides, overrides_n) = _or_cli(stress_dict.load_overrides)
    (hard_e_path, hard_e_n) = _or_cli(hard_e.load)
    (e_yo, e_yo_n) = _or_cli(e_to_yo.load)
    if verbose:
        print(f"Loaded Siri voice '{voice_.name}' from {_dbg(voice_dir)} in {(time.perf_counter() - t_load) * 1000:.1f}ms "
              f"({len(voice_.phone_map)} phoneme symbols, Espresso FastSpeech2-256)", file=sys.stderr)
        print(f"Loaded {overrides_n} stress overrides from {overrides}", file=sys.stderr)
        print(f"Loaded {hard_e_n} words in which е is said as э from {hard_e_path}", file=sys.stderr)
        print(f"Loaded {e_yo_n} е-as-ё words and stems from {e_yo}", file=sys.stderr)
    if verbose:
        loaded = stress_dict.loaded()
        if loaded is not None:
            print(f"Loaded the stress dictionary ({loaded[1]} word forms) from {_dbg(loaded[0])}", file=sys.stderr)
        else:
            print(f"No stress dictionary ({stress_dict.FILE_NAME}): suffix rules only", file=sys.stderr)

    if bind is not None:
        # Server mode: the voice stays loaded and every request is spoken with it.  The
        # server (FastAPI, uvicorn, the encoders) is imported here and only now: the command
        # line alone needs nothing of it.
        from . import server
        server.serve(server.Server(voice=voice_, host=bind, port=port, workers=workers, rate=rate, pitch=pitch,
                                   seed=seed, temp=temp, trim=trim, verbose=verbose))
        return

    if debug_io is not None:
        _debug_io(voice_, debug_io, rate, pitch)
        return

    chunks = voice.text_to_chunks(voice_, text, raw_phonemes)
    if not chunks:
        raise CliError("Input text produced no speakable phonemes")

    if dry_run:
        # Phoneme/duration inspection without vocoding
        for ci, chunk in enumerate(chunks):
            ids = voice_.phone_ids(chunk)
            (_, dec_len, align) = voice_.fs2.infer(ids, rate, pitch)
            print(f"chunk {ci + 1}/{len(chunks)} ({len(chunk)} phones): {' '.join(chunk)}", file=sys.stderr)
            print(f"  durations (10ms frames): {[int(a) for a in np.diff(align, prepend=0)]}", file=sys.stderr)
            print(f"  total frames: {dec_len} ({dec_len * 10} ms)", file=sys.stderr)
        return

    all_pcm = voice.synthesize_chunks(voice_, chunks, rate, pitch, seed, temp, trim, verbose)
    try:
        wav.write_pcm16_mono(out_path, 24000, all_pcm)
    except (OSError, RuntimeError) as e:
        raise CliError(str(e)) from None
    print(f"Wrote {_dbg(out_path)} ({len(all_pcm) / 24000:.2f}s, {len(all_pcm)} samples @ 24000 Hz 16-bit mono PCM, "
          f"voice: {voice_.name})", file=sys.stderr)


def _or_cli(fn):
    try:
        return fn()
    except (OSError, ValueError) as e:
        raise CliError(str(e)) from None


def _debug_io(v: voice.SiriVoice, mode: str, rate: float, pitch: float) -> None:
    """Binary tensor I/O for runtime cross-checks (see --help), the Rust binary's protocol."""
    data = sys.stdin.buffer.read()

    def rd_u32(b: bytes) -> int:
        if len(b) < 4:
            raise CliError("Truncated debug input")
        return struct.unpack("<I", b[:4])[0]

    fs2 = v.fs2
    if mode == "decoder":
        t = rd_u32(data[0:4])
        need = 4 + t * 256 * 4
        if len(data) < need:
            raise CliError(f"Debug decoder input too short: {len(data)} < {need}")
        inp = np.frombuffer(data, dtype="<f4", count=t * 256, offset=4)
        out = fs2.debug_decoder(inp, t).astype("<f4")
        sys.stdout.buffer.write(struct.pack("<I", t) + out.tobytes())
    elif mode == "encoder":
        l = rd_u32(data[0:4])
        need = 4 + l * 4
        if len(data) < need:
            raise CliError(f"Debug encoder input too short: {len(data)} < {need}")
        ids = np.frombuffer(data, dtype="<i4", count=l, offset=4)
        align, total, dec_in, dec_in_len = fs2.debug_encode(ids, rate, pitch)
        mel = fs2.debug_decoder(dec_in, dec_in_len)
        w = struct.pack("<I", len(align)) + align.astype("<i4").tobytes()
        w += struct.pack("<II", total, dec_in_len) + dec_in[:dec_in_len].astype("<f4").tobytes() + mel.astype("<f4").tobytes()
        sys.stdout.buffer.write(w)
    else:
        raise CliError(f"--debug-io expects encoder or decoder, not '{mode}'")
    sys.stdout.buffer.flush()
