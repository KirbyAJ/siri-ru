# siri-ru, the Python engine

**The same Siri Russian voice (Yelena), the same phonemes, the same server — in Python with
numpy, with no compiler and no binary to sign.**

The Rust engine ([`../README.md`](../README.md)) is a single executable; some antivirus
software refuses an unsigned one, and not every machine has a Rust toolchain. The Python
engine runs the very same FastSpeech2 + WaveRNN voice from a Python virtual environment:
`pip install` and go, on macOS, Windows and Linux. The two engines are developed together
and give the same output — the same phonemes and durations to the frame, the same lengths,
the same rendering — and the test suite holds them against each other.

```
make python                       # in the repository: python/.venv, and dist/python/ zipped
python/.venv/bin/python -m siri_ru "Привет, мир!"      # writes result.wav
```

## What you need

- Python 3.9 or newer (`python3 --version`), and the voice: `make voice` once, as for the Rust
  engine ([Where to get the voice](../README.md#where-to-get-the-voice)). Windows and Linux
  take the directory copied from a Mac.
- Nothing else: no compiler, no Rust, no Apple framework. numpy is the engine's only
  dependency; the speech server adds FastAPI, uvicorn and two encoders, all wheels.

## Install

In the repository:

```
make python-venv      # python/.venv with the engine installed (and the server's dependencies)
make python           # the same, then dist/python/ with the package, assets/ and the scripts, zipped
```

`dist/python/` is the distribution, complete on its own like the others: the package `siri_ru/`
next to `assets/`, with `scripts/`:

| script | |
|---|---|
| `scripts/install.sh`, `scripts/install.bat` | makes `.venv/` beside them and installs the engine into it, then speaks a phrase as a self-test |
| `scripts/serve.sh`, `scripts/serve.bat` | the speech server on `0.0.0.0:9000` (`serve.sh [host] [port [workers]]`) |
| `scripts/generate.sh`, `scripts/generate.bat` | speaks a text: `generate.sh "text" out.wav`, or `generate.sh -i text.txt out.wav` |
| `scripts/benchmark.sh`, `scripts/benchmark.bat` | how fast the engine is on this machine |

Or install the package anywhere you like:

```
pip install -e "python[server]"   # in the repository; `pip install python` without the server's parts
siri-ru "Привет, мир!"            # the script the install puts on the PATH; the same as python -m siri_ru
```

## Speak

The command line is the Rust binary's, option for option, except for `--threads` and `--split`
(see [Threads](#threads)):

```
python -m siri_ru "Привет, мир!"                      # writes result.wav
python -m siri_ru -o privet.wav "Как дела?"
echo "Привет, мир!" | python -m siri_ru
python -m siri_ru -i russian.txt -o russian.wav
python -m siri_ru --frames "Златая цепь на дубе том."  # the phonemes and their durations, no audio
python -m siri_ru --phonemes "p R $ V e t # , # M i r # ! ~"
python -m siri_ru --help
```

The voice, the stress files and the two е-lists are found as the Rust engine finds them: in
`$SIRI_RU_ASSETS`, else `assets/` next to the package (that is where a distribution has
them), else next to the Python that runs (a venv with `assets/` beside its `bin/`), else
`assets/` in the working directory (that is where the tests and the bench find them).
Everything [../README.md](../README.md) says about the text — stress, е as э, е as ё,
English words, digits — holds for the Python engine word for word: it is the same rules.

## Speech server

```
python -m siri_ru --bind 0.0.0.0                 # port 9000
curl localhost:9000/v1/audio/speech -H "Content-Type: application/json" \
     -d '{"model":"tts-1","input":"Привет","voice":"alloy","response_format":"aac"}' --output reply.aac
```

The server is the Rust server's: `POST /v1/audio/speech` and `GET /v1/models`, OpenAI's
request and error formats, `mp3` (the default), `aac`, `wav` and `pcm`, `"stream": true`
sending the audio sentence by sentence as each is made, the Authorization header accepted and
ignored, the same log lines on stderr. On FastAPI and uvicorn; mp3 is LAME (`lameenc`), aac
is FFmpeg's AAC-LC in ADTS (`av`).

The port is **9000** by default, where the Rust binary's is 9001, so the two can run side by
side on a Mac; `--port` changes it.

## Threads

The Rust engine synthesizes the sentences of a text on a thread each, and `--split` cuts a
long sentence into pieces made at once. Python threads do not help here: the vocoder's step
is a few dozen numpy calls on small arrays, numpy holds the interpreter's lock through them,
and a dozen threads measured slower than one. So the Python engine has neither option, and
does something else that suits numpy better:

- **Every sentence of a request is one row of the same tensors.** The vocoder is
  autoregressive — each step needs the sample the step before drew — but nothing stops it
  from stepping all sentences at once. The per-step cost (the calls, not the arithmetic) is
  paid once for all of them: on the author's machine 0.47 s per second of audio for one
  sentence alone, 0.20 s per second for each of five made together.
- **`--workers N`** runs N server processes on the port (uvicorn's workers), so requests
  that arrive together are spoken together on N cores; each loads the voice once. The
  default is 1.

Every row of a matrix product is the same whatever other rows it is computed with, so a
sentence's samples are the same made alone in a text of several sentences or in any other
company of sentences — the Rust engine's promise, kept another way. (A text of one single
sentence takes a different BLAS path from a text of several, and its samples can differ in
the last bit: see [The same rendering, another take](#the-same-rendering-another-take).)

## Performance

Wall-clock, on an M4 Pro (12 cores), the author's machine; `make python-bench` prints the
first three lines on yours:

| | Rust, 1 thread | Rust, 6 threads | Python, sentences together |
|---|---|---|---|
| the bench text (4 sentences, 8.5 s of audio) | 7.3 s | 3.4 s | 3.4 s |
| `russian.txt` (55.4 s, 5 sentences) | 42 s | 10.0 s (5 threads) | 14.0 s |
| `generated.txt` (97.4 s, 14 sentences) | 75 s | 22.4 s | 24.5 s |
| FastSpeech2 alone, a sentence of 1242 frames | 509 ms | — | 16 ms |
| WaveRNN alone, one sentence (6.9 s of audio) | 9.3 s | — | 3.3 s |

`make python-bench` prints the engine's figures on your machine, and the Rust binary's beside
them; `make bench` is the Rust one's.

What comes out of it:

- **A short text is spoken faster than the Rust engine speaks it on one thread** — twice
  as fast on the bench text — because numpy's BLAS does the matrix products better than a
  hand-written loop, and the sentences of the text are stepped together.
- **A long text goes about as fast as the Rust engine on all its threads**: within 10 % on
  fourteen sentences, and 1.4x slower on the five of `russian.txt`, where the Rust engine
  has a thread for each. The Python engine does it on one core; `--workers` gives the server
  that core count back for requests that arrive together.
- **The front-end** (text → phonemes) takes under a millisecond per sentence in Python
  against a few hundredths in Rust; nothing against the seconds of a sentence.

**The BLAS runs on one thread.** numpy's Windows and Linux wheels carry OpenBLAS, which puts
every matrix product on every core by default — for the vocoder's small matrices that is
three times slower than one thread, and the rounding of a product would depend on the number
of threads. The package sets `OPENBLAS_NUM_THREADS=1` (and `OMP_NUM_THREADS`, `MKL_NUM_THREADS`)
before numpy is imported, unless the variable is set already; macOS's Accelerate does not
care. `python -m siri_ru --help` says the same.

## The same rendering, another take

The Python engine reads the same graphs and the same weights, with the same rules in the same
order; what it cannot copy is the Rust engine's arithmetic to the bit, because the matrix
products are numpy's BLAS and the transcendental functions are numpy's, and they round in
another order than a hand-written loop. What that means:

- **Phonemes, chunks, pauses: identical.** The front-end is a transcription of the Rust one,
  and the tests hold every phoneme of the repository's texts, of a generated text, and of
  thousands of dictionary word forms against the Rust front-end's own output.
- **Durations and lengths: identical.** The FastSpeech2 mel comes out within 1.3e-6 of the
  Rust engine's (float32 rounding), and the predicted durations — which decide the length —
  are the same to the frame on every text tested; `--frames` prints the same numbers.
- **Samples: the same rendering, drawn anew.** The vocoder samples a code per sample from a
  distribution that is nearly flat most of the time (in 80 % of the steps the two best codes
  are within 0.5 of each other), so a difference of 1e-6 in the logits decides other draws
  within a few milliseconds, and the two engines' takes diverge as two takes of the Rust
  engine on two platforms do. Fed the Rust engine's own codes, the Python step predicts the
  same next code in 99.99 % of the steps (the test suite checks that); free-running, the
  10 ms envelopes of the two takes agree with a correlation of 0.98–0.99, the lengths are
  equal, and the audio is the same to the ear.

A build of the Rust engine for another platform differs from the macOS one in exactly this
way ([../AGENTS.md](../AGENTS.md), "Checking the audio against Apple's"): the samples are not
held as a hash, the lengths and the pauses are.

## If something goes wrong

Everything in [../README.md](../README.md) under that heading, and:

- **`No module named siri_ru`** — the venv is not active, or the package is not installed:
  use `python/.venv/bin/python` or `.venv\Scripts\python`, or `make python-venv`.
- **`aac needs the PyAV package` / `mp3 needs the lameenc package` / `No module named fastapi`**
  — the server's dependencies: `pip install -e "python[server]"`, or `pip install -r
  python/requirements.txt`.
- **The first start takes a moment longer** — the stress dictionary (3.2 million word forms,
  78 MB) is parsed with numpy in about a second and a half; a lookup is a binary search in
  the file's own bytes and takes microseconds.
- **Port 9000 is taken** — `--port`.

## Development

```
python/
  siri_ru/            the package: the Rust engine's modules, one for one
    assets.py         where the voice and the dictionaries are (assets.rs)
    stress_dict.py    stress-ru.txt, searched in its own bytes; the overrides (stress_dict.rs)
    hard_e.py, e_to_yo.py   the two е lists (hard_e.rs, e_to_yo.rs)
    g2p_ru.py, g2p_en.py   Russian text -> phonemes; English words in it (g2p_ru.rs, g2p_en.rs)
    espresso.py       the engine: FastSpeech2 and the WaveRNN in numpy, the sentences batched (espresso.rs)
    voice.py          SiriVoice: text -> phonemes -> PCM, the pauses, streaming (voice.rs)
    wav.py, mp3.py, aac.py   the server's response formats (wav.rs, mp3.rs, aac.rs)
    server.py         the OpenAI-compatible speech server on FastAPI (server.rs)
    cli.py, __main__.py     the command line (cli.rs, main.rs)
  tests/              unittest: the Rust tests ported, and parity with the Rust binary
  benches/synthesis.py, examples/   as the Rust ones
  scripts/            the distribution's install/serve/generate/benchmark scripts
  pyproject.toml, requirements.txt
```

```
make python-test     # the suite, with the parity tests (SIRI_RU_PARITY=1): the Rust binary
                     # and its examples/phonemes have to be built (make; cargo build --release --example phonemes)
make python-samples  # outputs/python/*.wav from the Python engine
make python-bench
```

`tests/test_text.py` holds the phonemes against the Rust front-end; `tests/test_parity.py`
holds `--frames`, the lengths, the envelopes and the vocoder's step (teacher-forced on the
Rust engine's codes) against the Rust binary, and is skipped where it is not built;
`tests/test_rendering.py` is the Rust rendering test against Apple's recording;
`tests/test_server.py` is the server's promise. The generated text `tests/data/generated.txt`
was written for the parity tests: numbers, е and ё words, hard-е words, prepositions, English
words, every mark, a sentence long enough to be cut.

When a rule changes in `src/`, change it the same way in `python/siri_ru/` — the parity tests
say at once when the two disagree.
