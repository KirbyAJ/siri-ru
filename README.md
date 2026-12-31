# siri-ru

**Russian text-to-speech with Apple's Siri voice, on macOS arm64, Windows x64 and Linux.**

По-русски: [README-RU.md](README-RU.md)

siri-ru runs Siri's Russian voice (Yelena) — her FastSpeech2 acoustic model and WaveRNN
vocoder — in pure Rust, without Apple's frameworks. It speaks from the command line, and it
can run as a speech server that OpenAI-compatible clients can use.

```
./target/release/siri-ru "Привет, мир!"      # writes result.wav
```

For the opening of Pushkin's *Ruslan and Lyudmila*, siri-ru and Apple's own `say` produce
recordings of the same length to within a fraction of a percent, with the same pauses; the
test suite checks that (`tests/data/original.wav` is Apple's recording).

## Where to get the voice

The voice is Apple's, and it is not in this repository: what is here is the engine alone.
Without the voice it will not speak, so this comes first.

macOS downloads the voice itself when Siri speaks Russian, and keeps it in its system assets:

```
/System/Library/AssetsV2/com_apple_MobileAsset_UAF_Siri_TextToSpeech/<purpose>/<hash>.asset/AssetData/
```

The asset's folder is named by a hash that differs between macOS versions, so there is no
need to look for it by hand: `make voice` finds the asset by its `Info.plist` and copies the
thirteen files the engine reads into `assets/voice/`.

```
make voice
```

If the voice is not on the Mac yet, the command says so. Then let macOS download it:
**System Settings → Siri → Language → "Russian (Russia)"**. Yelena is Siri's default female
Russian voice, and macOS fetches her on its own; Siri's language can be switched back
afterwards — the asset stays on disk. `make voice` finds the asset by itself, and nothing
else is needed.

To hear this voice through `say` there is only one way — **without `-v`**: `say "Привет"`.
While Siri's language is Russian and no other system voice is selected in System Settings,
`say` speaks with Siri's voice. `say -v Yelena`, though, is a different voice model that
merely shares the name (`say -v '?'` lists neither). The tools `tools/apple_says.py` and
`tools/apple_says_yo.py`, which measure how Apple's voice pronounces words, need exactly
that: `say` without `-v`. The engine was checked against asset version 1125; `make voice`
prints yours.

Windows and Linux have no system assets — there, the `assets/voice/` directory (35 MB) is
copied from a Mac. The same script assembles it from any directory that holds the asset:

```
SIRI_VOICE_SRC=/path/to/AssetData tools/fetch-voice.sh
```

## What you need

- macOS on Apple silicon, Windows x64, or Linux x64 or arm64
- A Mac, to get the voice: only macOS downloads Siri's asset; the other systems take a copy
  (see [Where to get the voice](#where-to-get-the-voice))
- [Rust](https://rustup.rs) (stable)
- `make` and `zip` for the commands below (both come with macOS)
- Python 3, only to rebuild the stress dictionary and to compare recordings

## Quick start

```
make voice                                             # the voice, from the macOS system assets, into assets/voice
make                                                   # builds target/release/siri-ru
./target/release/siri-ru "Привет, мир!"                # result.wav, 24 kHz 16-bit mono
./target/release/siri-ru -i assets/texts/russian.txt -o russian.wav
echo "Как дела?" | ./target/release/siri-ru -o kak-dela.wav
```

On Windows, use `dist\windows-x64\siri-ru.exe` in the same way, or double-click `generate.bat`
(it reads `russian.txt` next to it and writes `russian.wav`). `benchmark.bat` in the same
folder speaks `russian.txt` on one core, then on 2, 4, … up to every core, times each run
and prints a table:

```
 threads     wall time     speed        audio     vs baseline   same audio as 1 thread
 -------     ---------     -----        -----     -----------   --------------------
       1      42.00 s     1.32x     55.43 s   +    0.11 %   -
       2      23.28 s     2.38x     55.43 s   +    0.11 %   yes
       4      13.34 s     4.15x     55.43 s   +    0.11 %   yes
       8      10.60 s     5.23x     55.43 s   +    0.11 %   yes
      12      10.78 s     5.14x     55.43 s   +    0.11 %   yes
```

The baseline is Apple's own `say` of that text, 55.37 s. The times above were measured on a
12-core Mac; the script measures yours. Past 4 threads the longest sentence sets the time
(see `--split` below). `benchmark.bat -Threads "1,4,12"` picks the thread counts,
`-Runs 3` takes the best of three per count.

On Linux, `dist/linux-x64/` (or `dist/linux-arm64/`) has the same files with `generate.sh`,
`server.sh` and `benchmark.sh` in place of the `.bat` files. The binary is static, so the folder
runs on any Linux of that architecture with nothing to install. `./benchmark.sh` prints the same
table (`./benchmark.sh 1,4,12` picks the thread counts, `./benchmark.sh -r 3` takes the best of
three per count) and needs nothing but bash.

`make tests` runs the tests and writes a WAV of every text in `assets/texts/` to `outputs/` —
two minutes of speech to listen to.

## The voice, and where the files are

Everything siri-ru needs is in `assets/`:

| file | what it is |
|---|---|
| `voice/` | the voice: its phoneme symbols, the acoustic model and the vocoder. **Not in the repository** — `make voice` (see [Where to get the voice](#where-to-get-the-voice)) |
| `stress-ru-overrides.txt` | your corrections of the stress dictionary; **edit this one** |
| `hard-e-ru.txt` | the words and stems in which `е` is said as э (моде́ль → модэ́ль); **edit this one** too |
| `stress-ru.txt` | the stress dictionary, 3.2 million word forms; built by a script from the ruaccent dictionaries, see below |

siri-ru looks for `assets/` next to its executable, then in the working directory (or where
`$SIRI_RU_ASSETS` points). So it works from the repository as well as from a distribution
folder.

### Stress

Russian stress cannot be read off the spelling, and a wrong stress is heard at once. siri-ru
takes it, in this order:

1. from a mark in the text: a `+` after the stressed vowel (`молоко+`) or the accent character
   (`молоко́`);
2. from `assets/stress-ru-overrides.txt` — which is also where a word whose `ё` is not
   stressed goes (`трёхэта́жный`), because in every other case
3. `ё` carries the stress;
4. from `assets/stress-ru.txt`;
5. from suffix rules, which are wrong about half of the time.

The dictionary is in the repository (78 MB), so there is nothing to build. It is worth
rebuilding only after a change to the script or to the ruaccent dictionaries themselves — it
is downloaded from there and is about 81 MB after conversion:

```
make stress-dict          # writes assets/stress-ru.txt
```

And when a word is still stressed wrongly, put it in the overrides file — one word per line,
the word and the number of the vowel that is stressed, counted from 0:

```
стоит 1        стои́т
времени 0       вре́мени
```

This file is read before the dictionary. A word that is stressed two ways is fixed in it for
its common reading, and marked in the text for the other («Это сто+ит денег»). For the 700
most frequent such words the reading is already written down — the one Siri's own voice
gives — so it is worth adding a word here when one of the two readings keeps coming out
wrong. Every line was held against that voice with `tools/apple_says_stress.py`: a word
belongs here only when the voice stresses it otherwise than the dictionary does (обед is
both said обе́д by the voice and in the dictionary, so it has no line).

### е as э

Russian softens the consonant before `е`, and so do the letter-to-sound rules: «те́сто»,
«де́ло», «ме́ра». A word taken from another language may keep the consonant hard and say the
`е` as э instead: «моде́ль» is «модэ́ль», «се́кс» is «сэкс», «се́ксуально» is «сэксуа́льно».
Which words do is no rule («те́ст», but «те́сто»), so they are listed in
`assets/hard-e-ru.txt`. The list comes with siri-ru, holds what Siri's own voice does, and
is yours to edit like the stress overrides. One entry per line, written as the word sounds:
`э` where the `е` is said [э], the rest as spelled.

```
сэкс-           a stem: every word that begins with it — се́кс, се́ксуально, сексоло́г
тэмп            a word: this word form alone (температу́ра is not meant)
модель          моде́ль
модели          моде́ли — a word of its own: моде́ль and моде́ли are hard in Siri's voice,
                модели́ровать is not
```

An entry written without any `э` (`модель-`) says every `е` of it as э. A word that
matches is spoken as if it were spelled with `э` there: the consonant in front stays hard,
the vowel is э under the stress and its reduced sound elsewhere. To hear a word differently,
change its line or add one; `python3 tools/apple_says.py слово` says what Apple's voice
makes of each word (on a Mac where `say` speaks Russian with Siri's voice).

### е as ё

Language models spell ё with `е` everywhere: «надежный», «черный», «пошел», «поет», «трех»,
«ее». Read as written, that is «надЕжный» instead of «надЁжный». Whether an `е` is really a
ё is not in the spelling, so siri-ru asks the stress dictionary: it has the ё-reading of
the word («надёжный») and usually the е-spelling beside it, written the way the models write
it. A word with `е` is said with the ё

- at the one `е` whose ё-variant the dictionary has,
- when the word itself is not in the dictionary, or its own stress falls on the same vowel
  («поет» = «поёт», «трехсот» = «трёхсот»): then the `е` is only another way to spell that ё.

The `е` that is unstressed in its own reading stays as written — that is how an unstressed
ё is written («поднесено́», «решено́», «текло́»), and a word whose readings differ in stress
besides is another word («берег» — «берёг», «села» — «сёла») and keeps its `е`. What the
voice itself does with the е-written words was measured against Apple's own `say` with
`python3 tools/apple_says_yo.py слово`: it says «надёжный» for «надежный» as well, and keeps
«все», «осел» and «вес» with their е.

The words where both readings are words of their own («все» — «всё», «осел» — «осёл», «вес»
— «вёз», «сел» — «сёл», «ель», «мел» — «мёл», «лет» — «лёт») agree in the dictionary, so
they are kept by `assets/e-to-yo-ru-overrides.txt`; the same list says the words and stems
the rule leaves («чёрных», «четвёртую») or has neither spelling of. It comes with siri-ru
and is yours to edit like the stress overrides and hard-e-ru.txt. One entry per line,
written the way the word is said:

```
все            written with е: this word form stays as written
счёт           written with ё: this word form is said with its ё, however the rule reads it
трёх-          a stem: every word that begins with it is said with its ё
               (трехкомнатный -> трёхкомнатный)
```

From `#` on a line is a comment. The rule needs the stress dictionary (`stress-ru.txt`);
without it only this list decides.

### English words

A word in Latin letters inside Russian text is said in English with a Russian accent, as Siri
does («Привет Hello» → «хэло́у», «спасибо thanks» → «сэнкс»). A short word in capitals is
spelled («USB» → «ю-эс-би»), and names Russians have their own word for keep it: `iPhone` →
«айфон», `Windows` → «виндовс».

### Reading rules

A line break is read as a space; a sentence ends at `.`, `!` or `?`. `,`, `;`, `:` and a dash
are short pauses. Digits are read as Russian numerals.

## Options

| option | |
|---|---|
| `-o, --output FILE` | the WAV file to write (default `result.wav`) |
| `-i, --input-file FILE` | read the text from a file |
| `--rate F` | speaking rate, `1.0` is the voice's own (0.25–4.0) |
| `--pitch F` | pitch scale (default `1.0`) |
| `--seed N` | the random seed: the same text, seed and options give the same audio |
| `--threads N` | threads to synthesize the sentences of a text on (default: one per core); the audio is the same on any number |
| `--split` | also split a long sentence over the threads: faster, but not reproducible sample for sample |
| `--temp F` | sampling temperature of the vocoder (default `1.0`; `0` is deterministic) |
| `--no-trim` | keep the silence the model puts at the edges |
| `--frames` | print the phonemes and their durations, make no audio |
| `--phonemes` | the input is phonemes of the voice, not text |
| `-v, --verbose` | phonemes, durations, timings, which files were loaded |
| `-h, --help` | everything, including the server options |

## Speech server

With `--bind` siri-ru serves instead of speaking, and answers the API that OpenAI's clients
use for speech:

```
./target/release/siri-ru --bind 0.0.0.0 --port 9001
```

On Windows, double-click `server.bat`; on Linux, run `./server.sh` (`THREADS=4 ./server.sh` to
leave the machine to others). Then, from any machine that can reach it:

```
curl localhost:9001/v1/audio/speech -H "Content-Type: application/json" \
     -d '{"model":"tts-1","input":"Привет, как дела?","voice":"alloy","response_format":"aac"}' \
     --output reply.aac
```

| field | |
|---|---|
| `input` | the text (required, up to 4096 characters) |
| `response_format` | `mp3` (the default), `aac`, `wav` or `pcm` (24 kHz, 16-bit, mono) |
| `speed` | the speaking rate, 0.25–4.0 |
| `stream` | `true` sends the audio sentence by sentence, as each is spoken (`mp3`, `aac`, `pcm`) |
| `model`, `voice` | accepted and ignored: there is one voice |

The `Authorization` header is accepted and ignored too, so existing clients just work. For
example, with OpenAI's Python library:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:9001/v1", api_key="anything")
speech = client.audio.speech.create(
    model="tts-1", voice="alloy", input="Привет, мир!", response_format="mp3")
speech.write_to_file("reply.mp3")
```

`GET /v1/models` answers with the model names, for clients that look before they speak.

A long text starts arriving sooner with `"stream": true`: the first sentence is sent as soon
as it is made instead of after the whole text. The stream is the same audio as the whole file
for `aac` and `pcm`.

### As a background service on the Mac

`make launchctl-install` makes the server a launchd agent: it builds, writes
`~/Library/LaunchAgents/io.github.kirbyaj.siri-ru.plist` for this repository's own
`target/release/siri-ru` (with this repository's `assets/`), and starts it. The agent keeps
running when the terminal is closed, is started again by launchd whenever it stops, and comes
up at every login. It listens on `0.0.0.0:9001`: every machine on the network can reach it,
and there is no password. `LAUNCHD_BIND=127.0.0.1` keeps it to this Mac; `LAUNCHD_PORT` and
`LAUNCHD_THREADS` change the rest (`make launchctl-install LAUNCHD_BIND=127.0.0.1
LAUNCHD_PORT=9002`). The logs are in `~/Library/Logs/siri-ru/`.

| command | |
|---|---|
| `make launchctl-install` | builds, writes the plist and starts the agent |
| `make launchctl-status` | launchd's view of it — state, pid — and whether `GET /v1/models` answers |
| `make launchctl-logs` | the last 50 lines of its logs |
| `make launchctl-restart` | restarts it: after a rebuild, this puts the new binary to work |
| `make launchctl-stop` | stops it for this session; the plist stays, so it comes up again at login |
| `make launchctl-start` | starts it again |
| `make launchctl-uninstall` | stops it and removes the plist; the logs stay |

The plist is written by `make`; change the server's options through the variables, not the
file — the next `launchctl-install` writes it anew.

## Build, test, distribute

| command | |
|---|---|
| `make voice` | `assets/voice/` — Siri's voice, copied from the macOS system assets |
| `make` | the release binary |
| `make test` | the tests: the text rules, the stress files, the binary, and the rendering against Apple's recording |
| `make tests` | `make test`, then the sample WAVs in `outputs/` |
| `make bench` | how fast the engine is |
| `make dist-macos` | `dist/macos-arm64/` — the arm64 binary and `assets/` — and `dist/siri-ru-<version>-macos-arm64.zip` |
| `make dist-windows` | `dist/windows-x64/` — `siri-ru.exe`, `assets/`, `server.bat`, `generate.bat`, `benchmark.bat`, `russian.txt` — and its zip |
| `make dist-linux-x64` | `dist/linux-x64/` — the static Linux binary, `assets/`, `server.sh`, `generate.sh`, `benchmark.sh`, `russian.txt` — and its zip |
| `make dist-linux-arm64` | the same for Linux arm64, in `dist/linux-arm64/` — and its zip |
| `make dist-linux` | both Linux distributions |
| `make dist` | all of them |
| `make python` | the Python engine: `python/.venv` with its dependencies, and `dist/python/` — the package, `assets/`, the install and serve scripts — with `dist/siri-ru-<version>-python.zip`; see [The Python engine](#the-python-engine) |
| `make python-test` | the Python engine's tests, in `python/.venv`: the Rust tests ported, and the parity with the Rust binary |
| `make stress-dict` | rebuilds `assets/stress-ru.txt` from the ruaccent dictionaries |
| `make launchctl-install` | the server as a launchd agent on the Mac — see [As a background service](#as-a-background-service-on-the-mac) |
| `make clean` | |

Each distribution folder is complete on its own: the executable next to `assets/`, with the
stress dictionary.

The Windows binary is cross-built on the Mac, and needs two things once:

```
rustup target add x86_64-pc-windows-gnu
brew install mingw-w64
```

Without them `make dist-windows` says so and stops.

The Linux binaries are cross-built on the Mac too, as static executables: `cargo-zigbuild`
links them with Zig's musl, so they run on every distribution, in Docker and on Alpine.
They need two things once:

```
rustup target add x86_64-unknown-linux-musl aarch64-unknown-linux-musl
brew install zig cargo-zigbuild
```

Without them `make dist-linux-x64` and `make dist-linux-arm64` say so and stop. On a Linux
machine itself, `make` builds the native binary like on the Mac, with none of this.

## The Python engine

`python/` is the same engine in Python with numpy — the same voice, the same phonemes, the
same server — for where an unsigned binary is refused or no compiler is at hand: a virtual
environment instead of a build. It is developed together with the Rust one, and the test
suite holds the two against each other: the same phonemes and durations to the frame, the
same lengths, the same rendering (the samples are drawn anew, as a Rust build for another
platform draws them; [python/README.md](python/README.md) says what is identical and why).

```
make python                                          # python/.venv, and dist/python/ zipped
python/.venv/bin/python -m siri_ru "Привет, мир!"    # the Rust binary's options; the server: --bind, port 9000
```

The Rust engine synthesizes the sentences of a text on a thread each; the Python engine
steps all the sentences of a request together in one batch, which costs little more per step
than one sentence — a sentence alone is spoken faster than by the Rust engine on one thread,
a long text about as fast as by it on several — and has no `--threads` or `--split`; the
server's `--workers N` is N processes for requests that arrive together.
[python/README.md](python/README.md) has the rest.

## If something goes wrong

- **`no voice in the assets`** — there is no voice in `assets/voice/`: copy it with
  `make voice` (see [Where to get the voice](#where-to-get-the-voice)).
- **`assets directory not found`** — siri-ru did not find `assets/` next to its executable or
  in the working directory. Run it from the repository, or keep the folder next to the binary.
- **`stress-ru-overrides.txt is missing from the assets`** — the file comes with siri-ru and
  has to stay there, even empty.
- **A word is stressed wrongly** — mark it in the text, or add it to
  `assets/stress-ru-overrides.txt`.
- **The `е` of a word sounds too soft (модéль, сиксуально)** — the consonant in front of it
  has to stay hard: put the word, or its stem with a hyphen, into `assets/hard-e-ru.txt`
  (`тэст`, `сэкс-`).
- **`Unknown option '--voice'`** — there is one voice; the option no longer exists.

## Inside

`src/` is the engine and the front-ends, `tests/` the integration tests, `examples/` three
small programs showing how to use the library (`cargo run --release --example say -- "Привет"
hello.wav`), `benches/` the benchmark, `tools/` the scripts; `python/` the same engine in
Python with numpy, module for module, with its own tests and benchmark. [AGENTS.md](AGENTS.md)
has the notes for working on the code: where the rules come from, how the text is read, how
the audio is checked against Apple's, and how the two engines are kept alike.

## License

The code is under GNU GPL version 3 — see [LICENSE](LICENSE). Siri's voice belongs to Apple:
it is not part of the repository and is not covered by this license — `make voice` copies it
from your Mac, and your use of it is governed by your agreement with Apple. The stress
dictionary `stress-ru.txt` is built from the ruaccent project (MIT), Zaliznyak's dictionary
(CC BY-NC) and Wiktionary (CC BY-SA), so treat it as data for private use; the details are in
[AGENTS.md](AGENTS.md).
