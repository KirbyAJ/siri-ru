# siri-ru

Notes for whoever works on the code.  README.md is for users, README-RU.md the same in
Russian: how to build, speak and serve.

Russian text-to-speech in pure Rust: the Siri voice for Russian (Yelena), her FastSpeech2
acoustic model and Subscale-2 WaveRNN vocoder (`.espresso.net` + `.espresso.weights`), run
without a single Apple API on macOS arm64, Windows x64 and Linux.  The `siri-ru` binary speaks on
the command line, and with `--bind HOST` it is an OpenAI-compatible speech server.

## Layout

    Cargo.toml, Cargo.lock
    src/
      main.rs     the binary: calls cli::run and reports its error
      lib.rs      the library (`siri_ru`): the modules and what they re-export
      cli.rs      the options and what the binary does with them
      assets.rs   where assets/ is: $SIRI_RU_ASSETS, else next to the executable, else in
                  the working directory
      voice.rs    SiriVoice: loads the voice, text -> phonemes -> PCM (and the pauses)
      g2p_ru.rs   Russian text -> the voice's phonemes: the alphabet, the letter-to-sound
                  rules, stress, chunking into sentences
      e_to_yo.rs  e-to-yo-ru-overrides.txt: the е the models write for ё (надежный, пошел);
                  which words keep their е and which are said with their ё, the rule asks the
                  stress dictionary for the rest
      hard_e.rs   hard-e-ru.txt: the words and stems in which е is said as э (моде́ль)
      g2p_en.rs   English words inside Russian text (Apple's Nashville alphabet)
      stress_dict.rs  stress-ru.txt and stress-ru-overrides.txt
      espresso.rs the engine: Espresso FastSpeech2 and the Subscale-2 WaveRNN
      fp16.rs, mini_json.rs  what the engine's files are made of
      wav.rs, mp3.rs, aac.rs  the server's response formats
      server.rs   the OpenAI-compatible speech server
    tests/        integration tests, each file a crate: text.rs (the front-end), stress.rs,
                  rendering.rs (against tests/data/original.wav), cli.rs (the binary)
    benches/      synthesis.rs
    examples/     say.rs, phonemes.rs, server.rs
    assets/       voice/ (Apple's, so not in the repository: `make voice` puts it here, and
                  .gitignore keeps it out), stress-ru-overrides.txt, hard-e-ru.txt,
                  e-to-yo-ru-overrides.txt, texts/, windows/ (generate.bat,
                  server.bat, benchmark.bat + benchmark.ps1: times russian.txt on 1, 2, 4, ...
                  cores against Apple's 55.37 s), linux/ (generate.sh, server.sh,
                  benchmark.sh: the same table from bash); stress-ru.txt (generated, but part
                  of the repository)
    tools/        fetch-voice.sh, build-stress-dict.py, compare_wavs.py, apple_says.py,
                  apple_says_yo.py, apple_says_stress.py (what Apple's `say` makes of a word's
                  stress, and of every line of stress-ru-overrides.txt)
    Makefile      make voice, make, make test, make tests, make bench, make dist-macos,
                  make dist-windows, make dist-linux (x64 and arm64, static, linked with
                  Zig's musl through cargo-zigbuild), make launchctl-* (the server as a
                  launchd agent on the Mac: this repository's built binary and assets/);
                  make python (the Python engine: python/.venv and dist/python/), make
                  python-test, python-samples, python-bench, python-serve
    python/       the same engine in Python with numpy, one module per Rust module
                  (siri_ru/{assets, stress_dict, hard_e, e_to_yo, g2p_ru, g2p_en, espresso,
                  voice, wav, mp3, aac, server, cli}.py), its tests (unittest: the Rust tests
                  ported, and parity with the Rust binary), bench, examples, the
                  distribution's scripts, pyproject.toml; python/README.md is the user's
                  side.  See "The Python engine" below.

`tests/rendering.rs` holds the audio against Apple's recording and against itself: the
length, the pauses, no sample at full scale, the same samples on any number of threads (see
"Checking the audio against Apple's").

### The voice

There is one voice, Siri's Russian voice (Yelena), and no option picks another: the engine
loads `assets/voice`, in the assets directory (`$SIRI_RU_ASSETS`, else `assets` next to the
executable, else `assets` in the working directory).  **The voice is Apple's and is not part
of the repository** - `.gitignore` keeps `assets/voice/` out, and what is published is the
engine alone.  `make voice` (`tools/fetch-voice.sh`) copies its files from the macOS system
assets, where the voice is once macOS has downloaded it for Siri: the asset
`com.apple.siri.tts.voice.ru_RU.yelena.neural.premium` under
`/System/Library/AssetsV2/com_apple_MobileAsset_UAF_Siri_TextToSpeech/<purpose>/<hash>.asset/AssetData/`.
The hash differs between macOS versions, so the script finds the asset by its `Info.plist`
(`MobileAssetProperties:Name` is `yelena`) and takes the newest of several.  macOS downloads
the voice when Siri speaks Russian (System Settings > Siri > Language), and `say` without
`-v` then speaks with it, it being the system's default Russian voice; `say -v Yelena` is
another voice that only shares the name, and `say -v '?'` lists neither.  Everything here was
checked against content version 1125 (the script prints the version it copied).  Windows and
Linux have no system assets: they take the directory copied from a Mac, which
`SIRI_VOICE_SRC=DIR tools/fetch-voice.sh` assembles from anywhere.  README.md, "Where to get
the voice" (README-RU.md is the same in Russian), is the user's side of this.  The files:

| file | what it is |
|---|---|
| `symmap.json` | the phoneme symbols of the voice and their token IDs |
| `fastspeech2/encoder`, `fastspeech2/decoder` | the acoustic model: phonemes -> 80-band Mel spectrogram |
| `wavernn_h448_s0.0_fp32.sub2.gumbel.16.espresso.*` | the vocoder: Mel spectrogram -> 24 kHz audio |
| `Info.plist`, `gryphon.cfg` | Apple's metadata of the asset; only the voice's name in `Info.plist` is read |

A distribution (`make dist-macos`, `make dist-windows`, `make dist-linux-x64`, `make dist-linux-arm64`)
is the executable next to `assets/`.

### Checking the audio against Apple's

Synthesis is deterministic within a build: the same text and options give the same samples
every time, on one thread or on twelve, and `tests/rendering.rs` checks both.  The samples
themselves are not held as a hash: floating point differs between CPUs and compilers, so the
macOS, Windows and Linux builds do not give the same bytes, and a hash of the audio would
only hold on the machine it was taken on.  What is held against Apple is what survives
that: `tests/rendering.rs` renders `assets/texts/russian.txt` and compares it with
`tests/data/original.wav`, Apple's own `say` of that text, which is part of the repository -
the length within 1 %, the pauses, and no sample at full scale.  `make test` runs it (in a
release build; a debug build renders one phrase).

To see how two renderings of a text differ, ours and Apple's for instance:

```
say --data-format LEI16@24000 -o apple.wav -f assets/texts/russian.txt
python3 tools/compare_wavs.py apple.wav outputs/russian.wav
```

No `-v` there, on purpose: Siri's voice is the system's default Russian voice while Siri's
language is Russian, and that is the only way `say` reaches it.  `say -v Yelena` is another
voice that only shares the name - 6 % longer on this text, with another timbre.

It prints both lengths, the speech segments of each, and for every segment of the first
file where it lies in the second and how much longer it is there (Python 3 only).

## How text is read

As Apple's own `say` reads it - plain `say`, without `-v` (see "The voice") - which was
measured against its output:

- a line break is a word boundary; a sentence ends at `.`, `!` or `?` only;
- `,`, `;`, `:`, a dash and an ellipsis are clause marks: the acoustic model makes the
  short pause after them itself (0.15 to 0.45 s, as in Apple's audio);
- a sentence is synthesized in one piece, the sentences of a text at the same time; one too
  long for the acoustic model (251 phonemes) is cut at its last clause mark;
- a preposition is spoken with the word after it, so its last consonant keeps its voice
  before a vowel or a sonorant: «в облаках», «из воды», «под ним», «без окон» (and is
  devoiced elsewhere: «в темнице», «без друга»);
- the consonant before `е` is soft, except in the words and stems of `assets/hard-e-ru.txt`,
  where the `е` is said as э (see "е as э");
- the е the models write for ё («надежный», «пошел», «поет») is said with the ё the stress
  dictionary has for the word; which words keep their е («все», «осел», «мел») and which are
  said with their ё whatever the rule reads is `assets/e-to-yo-ru-overrides.txt` (see
  "е as ё").

## Russian stress dictionary

Russian stress cannot be derived from the spelling: the voice has to know which vowel of a
word is stressed.  It asks two files:

- `stress-ru-overrides.txt` is yours.  It comes with siri-ru, is always loaded, and is asked
  first: put the words here that the dictionary gets wrong or says with another stress than
  you mean.
- `stress-ru.txt` is generated, a dictionary of about 3.2 million word forms, and is part of
  the repository (78 MB).  A word it does not have is guessed from suffix rules, which is
  wrong about half of the time (`повтОрить`); `make stress-dict` rebuilds it.

### The overrides file

One word per line, the word and the number of the vowel that is stressed, counted from 0:

```
стоит 1        стои́т
времени 0       вре́мени
```

Capitals and any whitespace between the two will do; from `#` on a line is a comment.  A
stress marked in the text (`+` after a vowel, or U+0301) still comes first, so a word that is
stressed two ways can be fixed for its common reading and marked in the text for the other:

```
siri-ru "Избушка стоит"          стои́т, from the overrides file
siri-ru "Это сто+ит денег"       сто́ит, marked in the text
```

Every line is there for one reason: Apple's voice stresses the word otherwise than
`stress-ru.txt` does.  `tools/apple_says_stress.py --overrides` holds each line against `say`
(the voice's recording against our rendering of the word with each of its vowels stressed in
turn, and against the word as the front-end says it with the overrides emptied); a line is
dropped only when the word without it is said as the voice says it, otherwise it stays with the
voice's stress.  That is how обед left the file: the voice says обе́д, as the dictionary does.
`--check-file words.txt` holds a list of words against the voice as things are, after a change;
`--yo` also tries the е as ё where the voice may read it otherwise than the front-end's rule
(гнезда, пчелы: the voice says е).  `say` is deterministic, but the measurement is not the ear:
a word the voice says fast (пожалуйста: «пажа́лста», 630 ms) is told from its readings by the
durations and the frame-by-frame bands, not by the DTW alone.

The file has to be there: without it siri-ru does not start.  It is looked for in the
assets directory, like the dictionary.

`stress-ru.txt` **is part of the repository**, so nothing has to be built to run or test;
`make stress-dict` rebuilds it after a change to the script or to the upstream dictionaries:

```
make stress-dict                   # the same as python3 tools/build-stress-dict.py
```

The script downloads two dictionaries, checks their SHA-256, and writes `stress-ru.txt`
(about 81 MB) to `assets/`.  It needs Python 3 and nothing else.  The downloads are
kept in `dict-src/`, which git ignores; add `--no-download` to rebuild offline.

### Where the dictionaries come from

<https://huggingface.co/ruaccent/accentuator>, the `dictionary` folder of the
[ruaccent](https://github.com/Den4ikAI/ruaccent) project by Denis Petrov:

| file | size | sha256 |
|---|---|---|
| `accents.json.gz` | 20,954,156 bytes | `aa460ebba90de00fbbf3d41d121961f605b98667e45efb7920f127473b15515e` |
| `omographs.json.gz` | 219,047 bytes | `04a9e81c68d65f65ba493fe0110f99e79087548c2beeec3032e2b66e28706f36f` |

`accents.json` lists word forms with the stress marked as a `+` in front of the stressed
vowel; `omographs.json` lists the words that have several stressings.  The word forms were
compiled from Zaliznyak's grammatical dictionary and Wiktionary.

ruaccent is published under the MIT license.  Zaliznyak's dictionary is CC BY-NC and
Wiktionary text is CC BY-SA, so treat `stress-ru.txt` as data for private use; it is in the
repository, `make stress-dict` rebuilds it, and `make dist-*` copy it into the distribution.

### How the engine uses it

The engine looks for the dictionary as `$SIRI_RU_STRESS_DICT`, then as
`assets/stress-ru.txt`; the overrides as `assets/stress-ru-overrides.txt`.  A word's stress is
decided in this order:

1. an explicit mark in the text (`+` after a vowel, or U+0301);
2. `stress-ru-overrides.txt` — before `ё`, because that is where the few words go whose `ё`
   is not stressed (`трёхэта́жный`);
3. `ё`, which is stressed everywhere else;
4. `stress-ru.txt`.  The file holds one reading for a word whose stress depends on context
   (about 19,700, such as `за́мок` / `замо́к`), and that reading is used;
5. suffix rules.

For the 1,920 most frequent of those two-reading words the overrides hold the reading
Apple's voice gives the word on its own (679 lines at the end of the file): each was spoken
by `say` and compared with every reading, the nearest kept, and that only where it was
clearly nearer (a gap of 3 and more).  In 709 of them Apple reads differently from
`stress-ru.txt`, which holds the rarer reading there (`по́сле`, `вы́ходят`, `постели́`).
Left with the dictionary, on purpose: `позвони́шь` and `добро́м`, where Apple is not
normative (`позво́нишь`, `до́бром`); `вну́чки`, where Apple has the rarer reading; `счета`,
`счету` and `горе`, where both readings are common and Apple's was not at the noise floor;
and the pairs where both readings are common in text and only the sentence can tell:
`моря`, `вина`, `мука`, `муки`, `пары`, `пили`, `дели`, `зову`, `рою`, `роя`, `замок`,
`замка`, `замке`, `замком`, `замков`.  Mark such a word in the text when the other reading
is meant (`замо+к`).

`--verbose` and the server's start-up message report both files.

Every `make dist-*` copies `stress-ru.txt` into `dist/<platform>/assets/`.

## е as э

Russian softens the consonant before `е`, and the letter-to-sound rules do the same.  A word
taken from another language may keep the consonant hard and say the `е` as э instead:
«моде́ль» is «модэ́ль», «се́кс» is «сэкс», «се́ксуально» is «сэксуа́льно».  Which words do is a
list, not a rule («те́ст», but «те́сто»; «сте́нд», but «сте́ндовый» in Siri's own voice):
`assets/hard-e-ru.txt`, read by `hard_e.rs`.  It comes with siri-ru, has to be there like the
stress overrides, and is the user's to edit.

One entry per line, written as it sounds - `э` where the `е` is said [э] - and from `#` on a
line is a comment:

    сэкс-      a stem: every word that begins with it (се́кс, се́ксуально, сексоло́г)
    тэмп       a word: this word form alone (температу́ра is not meant)

An entry without any `э` says every `е` of it as э.  In `word_to_ru_phones` the listed `е`
become `э` before the orthographic rules and the letter-to-sound rules run, so everything
downstream is what the rules make of `э`: a hard consonant, `E` under the stress and `I`
elsewhere (`модэль` → `m ^ d E L`, `сэксуально` → `s I k s J a L n @`).  The list is asked
before the measured table `RU_LEXICON`, so an entry wins over a measured pronunciation.

### Where the list comes from

Apple's own voice, word by word.  On a Mac whose Russian voice for `say` is Siri's - `say`
without `-v`, Siri's language set to Russian - `say` speaks with the very voice siri-ru runs, so a word's reading can be measured: Apple's
recording against our rendering of each candidate phoneme string, the word respelled with
`э` at each of its `е` (which the front-end reads as a hard consonant and э).

    python3 tools/apple_says.py модель текст         # what Apple's voice makes of their е

The tool prints the nearest candidate and how sure it is; its docstring says how the
distance is taken.  The entries of the file were made that way, and a stem is only used
where every measured word that begins with it is said the same way - Apple is word by
word, not root by root («сте́нд» is hard, «сте́ндовый» is not; «моде́ль» and «моде́ли» are,
«модели́ровать» is not), so there are single words next to the stems, and a stem is never
allowed to reach a word that was measured otherwise (`интэ́р-` would catch «интере́с»).

## е as ё

Language models spell ё with е: «надежный», «черный», «пошел», «поет», «трех», «ее». The
front-end says such a word with the ё the stress dictionary has for it, when the word's own
reading agrees with that variant (the same vowel carries the stress: «поет» = «поёт»); an е
that is unstressed in its own reading stays («поднесено́», «села» — «сёла»), and so does a
word whose readings differ in stress besides («берег» — «берёг»). Which words keep their е
where the dictionary agrees anyway («все» — «всё», «осел» — «осёл», «мел» — «мёл», «лет» —
«лёт») and which words and stems are said with their ё whatever the rule reads («чёрных»,
«четвёртую», «трёх-») is `assets/e-to-yo-ru-overrides.txt` — the user's, like the stress
overrides and hard-e-ru.txt; `src/e_to_yo.rs` reads it, `tools/apple_says_yo.py` measures
what Apple's own voice makes of the е-written words. See "е as ё" in README.md.

## Threads

Synthesis only reads the voice, so it uses every CPU core: the sentences of a text are
synthesized at the same time (`--threads`, one per core by default) and the server
synthesizes requests that arrive together at the same time too.  The audio is the same as
on one thread, sample for sample.

A single long sentence cannot be split that way.  `--split` also vocodes each sentence in
several pieces at once when a text has fewer sentences than threads: about 4 to 5 times
faster for a long sentence, but the pieces are joined with a 20 ms cross-fade and that
sentence's audio then depends on the number of pieces.  Off by default.

## English words in Russian text

A word in Latin letters inside Russian text is said in English with a Russian accent, as
Siri's Russian voice does: the English front-end supplies its phonemes and stress, which are
written in Russian letters and spoken by the Russian rules («Привет Hello» → «хэло́у»,
«thanks» → «сэнкс», «server» → «сёрвер»).  A short word in capitals is an acronym and is
spelled («USB» → «ю-эс-би»).  Names Russians have their own word for keep it: `iPhone` →
«айфон», `Windows` → «виндовс», `Linux` → «линукс`, `Apple` → «эппл`, `Siri` → «сири».

## The server's port

`make launchctl-install` (README.md, "As a background service on the Mac") runs the server
as a launchd agent on 0.0.0.0:9001, and the agent comes up at every login - so on a Mac
where it is installed, 9001 is taken.  To try the server by hand, bind another port:
`cargo run --release -- --bind 127.0.0.1 --port 9002` (or `make launchctl-stop` the agent
first).  `tests/cli.rs` needs no such care: it starts the server on port 0 and reads the
port the operating system picked from the banner.

## Streaming

With `"stream": true` in the request, the server sends the audio sentence by sentence, each
as soon as it is made, in a chunked HTTP response; the first audio arrives after the first
sentence instead of after the whole text.  It does for mp3, aac and pcm; `wav` carries its
length in its first bytes and is always sent whole.  The stream is the same audio as the
whole file: aac and pcm byte for byte, mp3 without the Info tag frame that opens the file
(its counts are only known at the end, and a placeholder makes some decoders stop early), so
the encoder's delay of 22 ms is not trimmed there.  A client that stops reading is let go as
soon as the sentence being made is finished.

## The Python engine

`python/siri_ru` is the Rust engine transcribed into Python on numpy: the same graphs, the
same weights, the same front-end rules in the same order, the same server routes and
refusals.  It exists for where an unsigned binary is refused or no compiler is at hand; the
two are developed together, and the parity tests (`python/tests/test_parity.py`,
`test_text.py`) hold them against each other - run them with `make python-test`, which
needs the Rust binary and `examples/phonemes` built.  When a rule changes in `src/`, change
it the same way in `python/siri_ru/`; the tests say at once when the two disagree.

What is the same and what is not:

- **Phonemes, chunks, pauses, durations: identical** to the frame.  The front-end is a
  transcription, and the FastSpeech2 mel comes out within 1.3e-6 of the Rust engine's, which
  leaves the alignment (and so the length) the same on every text tested.  `--frames` prints
  the same numbers on both.
- **Samples: the same rendering, drawn anew.**  The matrix products are numpy's BLAS and the
  functions are numpy's, so a result differs from the Rust loops in the last bits; the
  vocoder's distribution is nearly flat most of the time (80 % of the steps have their two
  best codes within 0.5), so the takes diverge within milliseconds, as the Rust builds of
  two platforms do from each other.  Fed the Rust engine's codes (`vocode(..., forced=)`),
  the Python step predicts the same next code in 99.99 % of the steps - that is the test of
  the step's arithmetic, and `test_parity.py` runs it.

How it is built, and why it differs from the Rust engine's shape:

- **No threads.**  numpy holds the interpreter's lock through the small arrays of the
  vocoder's step (a dozen Python threads measured slower than one), so there is no
  `--threads` and no `--split`.  `vocode_batch` steps every sentence of a request at once,
  one row of the same tensors: the per-step cost is paid once for all of them, and every row
  of a BLAS product is the same whatever other rows it is computed with (for two rows or
  more - a single row takes another path, so a sentence alone can differ in the last bit from
  the same sentence in a text; the tests pin the property for batches).  `stream_chunks`
  emits the sentences as their frames complete, in order; a client that stops reading sets
  `stop`, which the vocoder asks after every frame.
- **The BLAS on one thread** (`OPENBLAS_NUM_THREADS=1` set in `siri_ru/__init__.py` before
  numpy is imported, unless set already): numpy's OpenBLAS wheels put every product on every
  core, which is three times slower for these matrices and rounds by the thread count.
  Accelerate (macOS wheels) does not care.
- **The stress dictionary is searched in its own bytes** (`stress_dict.Dict`): numpy parses
  and checks the 3.2 million lines at once, the words stay in the file's bytes, and a lookup
  is a binary search over line offsets - a Python dict of them would cost seconds and a few
  hundred MB.  The overrides, lower-cased, go through the same `Dict`.
- **The server** is FastAPI + uvicorn, imported only when `--bind` is given, so the command
  line runs on numpy alone; mp3 is LAME through `lameenc`, aac FFmpeg's AAC-LC through
  PyAV.  The default port is 9000 (the Rust binary's 9001), so both can serve on one Mac.
  `--workers N` is uvicorn's workers: N processes, the socket bound by the main process
  before the banner (so `--port 0` works, as `tests/test_server.py` needs).
- **Numbers to know** (M4 Pro): FastSpeech2 is 20-40x faster than the Rust loops (BLAS),
  the vocoder 1.5x faster for one sentence (0.47 s per second of audio against 0.71); a
  text of four sentences takes what the Rust engine takes on six threads (3.4 s), fourteen
  sentences within 10 % of six threads, the five of `russian.txt` 1.4x longer than on five
  threads (`make python-bench` prints the table on the machine at hand).
