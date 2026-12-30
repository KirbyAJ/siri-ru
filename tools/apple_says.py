#!/usr/bin/env python3
"""What Apple's `say` makes of the е of Russian words: a hard consonant and э, or a soft one.

    python3 tools/apple_says.py модель секс тест
    python3 tools/apple_says.py --list            # every entry of assets/hard-e-ru.txt

`siri-ru` speaks with Siri's Russian voice, and on a Mac where that is the system's Russian
voice `say` speaks with it too - called without `-v`: `say -v Yelena` is another voice that
only shares the name - so Apple's recording of a word can be compared with our
rendering of every candidate reading: the word respelled with э at some of its е (the
front-end reads that as a hard consonant and э).  The nearest candidate is what Apple's
voice said, and is what assets/hard-e-ru.txt holds.

The distance between two recordings is the mean cost of the time-warped path between their
MFCC sequences, silent frames left out.  Two renderings of the same phonemes that differ
only in the vocoder's seed are 8 to 10 apart - that is the noise floor, the `floor` column.
`excess` is how far the best candidate is above it: 0 to 2 means Apple said exactly that; 5
or more means it is only the best of what was tried.  `gap` is the distance to the nearest
candidate that reads another set of the word's е as э: how sure the answer is.

A word is given as `слово`, or as `слово+N` with the number of its stressed vowel when the
stress dictionary does not have it or has it wrong.  Python 3, `say`, and the release build
(`make`); nothing else.
"""

import array
import atexit
import math
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_ASSETS = os.environ.get('SIRI_RU_ASSETS', os.path.join(ROOT, 'assets'))
BIN = os.path.join(ROOT, 'target/release/siri-ru')
PHONEMES = os.path.join(ROOT, 'target/release/examples/phonemes')
SEEDS = (42, 43)

# The front-end reads the words of assets/hard-e-ru.txt as э already, which would take the
# soft reading away from a word that is listed.  So it runs on a copy of the assets with an
# empty list (`assets_copy`, made by main): every reading is made from scratch, the list
# decides nothing here.
ASSETS = None
STRESS = None

VOWELS = 'аеёиоуыэюя'
VOWEL_SYMS = set('aAeEiy$^I@oOuUJYH')
NO_SOFT = 'жшцчщй'

# ---------------------------------------------------------------- the recordings

BANDS, NCEP, FFT, FMIN, FMAX, HOP_MS, WIN_MS = 40, 13, 1024, 100.0, 5500.0, 10, 25
RATE = 24000
WIN = RATE * WIN_MS // 1000
WINDOW = [0.5 - 0.5 * math.cos(2.0 * math.pi * i / (WIN - 1)) for i in range(WIN)]
_COS = [[math.cos(math.pi * (b + 0.5) * k / BANDS) for b in range(BANDS)] for k in range(NCEP)]
_SQRT = math.sqrt(2.0 / BANDS)


def read_wav(path):
    """Samples of a 16-bit PCM WAV file, scaled to -1..1."""
    with wave.open(path, 'rb') as w:
        raw = w.readframes(w.getnframes())
    samples = array.array('h')
    samples.frombytes(raw)
    if sys.byteorder == 'big':
        samples.byteswap()
    return [s / 32768.0 for s in samples]


def fft(re, im):
    n = len(re)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            re[i], re[j] = re[j], re[i]
            im[i], im[j] = im[j], im[i]
    length = 2
    while length <= n:
        ang = -2.0 * math.pi / length
        wl_re, wl_im = math.cos(ang), math.sin(ang)
        for i in range(0, n, length):
            w_re, w_im = 1.0, 0.0
            half = length // 2
            for k in range(i, i + half):
                u_re, u_im = re[k], im[k]
                v_re = re[k + half] * w_re - im[k + half] * w_im
                v_im = re[k + half] * w_im + im[k + half] * w_re
                re[k], im[k] = u_re + v_re, u_im + v_im
                re[k + half], im[k + half] = u_re - v_re, u_im - v_im
                w_re, w_im = w_re * wl_re - w_im * wl_im, w_re * wl_im + w_im * wl_re
        length <<= 1


def _hz_to_mel(f):
    return 2595.0 * math.log10(1.0 + f / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


_edges = [_mel_to_hz(_hz_to_mel(FMIN) + (_hz_to_mel(FMAX) - _hz_to_mel(FMIN)) * i / (BANDS + 1)) for i in range(BANDS + 2)]
_bins = [int(round(f * FFT / RATE)) for f in _edges]
FILTERS = []
for _b in range(BANDS):
    _lo, _mid, _hi = _bins[_b], max(_bins[_b] + 1, _bins[_b + 1]), max(_bins[_b] + 2, _bins[_b + 2])
    FILTERS.append((_lo, [(k - _lo) / (_mid - _lo) for k in range(_lo, _mid)] + [(_hi - k) / (_hi - _mid) for k in range(_mid, _hi)]))


def mfcc(path):
    """13 MFCCs of every 10 ms of a recording, the frames quieter than the loudest one by
    40 dB left out: the pause before a word and inside a stop does not count."""
    x = read_wav(path)
    hop = RATE * HOP_MS // 1000
    frames = []
    for start in range(0, max(1, len(x) - WIN + 1), hop):
        re = [0.0] * FFT
        for i, v in enumerate(x[start:start + WIN]):
            re[i] = v * WINDOW[i]
        im = [0.0] * FFT
        fft(re, im)
        power = [re[k] * re[k] + im[k] * im[k] for k in range(FFT // 2)]
        row = []
        for lo, flt in FILTERS:
            acc = 0.0
            for w_, p in zip(flt, power[lo:]):
                acc += w_ * p
            row.append(10.0 * math.log10(acc * 1e-4 + 1e-10))
        frames.append((10.0 * math.log10(sum(power) * 1e-3 + 1e-12), row))
    peak = max(e for e, _ in frames)
    frames = [row for e, row in frames if e > peak - 40.0]
    mean = [sum(f[b] for f in frames) / len(frames) for b in range(BANDS)]
    return [[sum((f[b] - mean[b]) * ck[b] for b in range(BANDS)) * _SQRT for ck in _COS] for f in frames]


def dtw(a, b, band=0.25):
    """Mean cost of the cheapest path through the frames of `a` and `b`, allowed to drift
    by a quarter of the length."""
    n, m = len(a), len(b)
    w = max(2, int(band * max(n, m)))
    inf = float('inf')
    prev = [inf] * (m + 1)
    prev[0] = 0.0
    for i in range(1, n + 1):
        cur = [inf] * (m + 1)
        fa = a[i - 1]
        for j in range(max(1, i - w), min(m, i + w) + 1):
            fb = b[j - 1]
            cost = math.sqrt(sum((x - y) * (x - y) for x, y in zip(fa, fb)))
            best = prev[j - 1]
            if prev[j] < best:
                best = prev[j]
            if cur[j - 1] < best:
                best = cur[j - 1]
            cur[j] = best + cost
        prev = cur
    return prev[m] / (n + m)


# ---------------------------------------------------------------- the candidates

def front_end(texts):
    """The phonemes the front-end makes of texts, by `cargo run --example phonemes`."""
    fed = ''.join(t + '.\n' for t in texts)
    env = dict(os.environ, SIRI_RU_ASSETS=ASSETS)
    out = subprocess.run([PHONEMES], input=fed.encode('utf-8'), capture_output=True, check=True, env=env).stdout.decode('utf-8')
    lines = out.strip('\n').split('\n')
    if len(lines) != len(texts):
        sys.exit(f'the phonemes example made {len(lines)} lines of {len(texts)} texts:\n{out}')
    return lines


def render(phonemes, seed, path):
    env = dict(os.environ, SIRI_RU_ASSETS=ASSETS)
    subprocess.run([BIN, '--phonemes', '--seed', str(seed), '-o', path, phonemes], cwd=ROOT, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def apple(word, path):
    subprocess.run(['say', '--data-format', 'LEI16@24000', '-o', path, word.capitalize() + '.'], check=True)


def with_stress(word, index):
    """`+` after the vowel number `index` of the word, as the front-end reads stress marks."""
    out, n = [], -1
    for ch in word:
        out.append(ch)
        if ch in VOWELS:
            n += 1
            if n == index:
                out.append('+')
    return ''.join(out)


def hardenable(word):
    """Positions of the letters е behind a consonant that can be soft (not ж ш ц ч щ й):
    only those can be read as э.  Behind a vowel the е keeps its /j/ in Apple's voice
    (проект, диета), which is no question here."""
    return [i for i, ch in enumerate(word) if ch == 'е' and i > 0 and word[i - 1] not in NO_SOFT and word[i - 1] not in VOWELS and word[i - 1] not in 'ьъ']


def readings(word, stress):
    """[(label, phonemes)]: the word with every choice of its е read as э.  The label has
    э and е at the positions that could be read either way, `_` elsewhere."""
    positions = hardenable(word)
    k = len(positions)
    subsets = [[positions[b] for b in range(k) if mask >> b & 1] for mask in range(1 << k)] if k <= 3 else \
        [[]] + [[p] for p in positions] + [list(positions)]
    spelled, labels = [], []
    for hard in subsets:
        spelled.append(with_stress(''.join('э' if i in hard else ch for i, ch in enumerate(word)), stress))
        labels.append(''.join('э' if i in hard else 'е' if i in positions else '_' for i in range(len(word))))
    return list(dict.fromkeys(zip(labels, front_end(spelled))))


def assets_copy():
    """A directory that is the assets, with an empty hard-e-ru.txt: (its path, the stress
    dictionary in it or None)."""
    global ASSETS, STRESS
    ASSETS = tempfile.mkdtemp(prefix='siri-ru-apple-says-')
    for name in ('voice', 'stress-ru-overrides.txt', 'stress-ru.txt'):
        if os.path.exists(os.path.join(REAL_ASSETS, name)):
            os.symlink(os.path.join(REAL_ASSETS, name), os.path.join(ASSETS, name))
    open(os.path.join(ASSETS, 'hard-e-ru.txt'), 'w').close()
    STRESS = os.path.join(ASSETS, 'stress-ru.txt') if os.path.exists(os.path.join(ASSETS, 'stress-ru.txt')) else None


def stress_dictionary(words):
    """{word: number of the stressed vowel} for the words the dictionary has."""
    want = set(words)
    found = {}
    if STRESS is None:
        return found
    with open(STRESS, encoding='utf-8') as f:
        for line in f:
            w, _, rest = line.partition('\t')
            if w in want:
                found[w] = int(rest.split()[0])
    return found


def listed():
    """The word entries of assets/hard-e-ru.txt, and for a stem the three shortest word
    forms of the stress dictionary that begin with it."""
    words, stems = [], []
    with open(os.path.join(REAL_ASSETS, 'hard-e-ru.txt'), encoding='utf-8') as f:
        for line in f:
            entry = line.split('#')[0].strip().split()
            if not entry:
                continue
            entry = entry[0].lower().replace('э', 'е')
            (stems if entry.endswith('-') else words).append(entry.rstrip('-'))
    found = {s: [] for s in stems}
    if STRESS is not None:
        with open(STRESS, encoding='utf-8') as f:
            for line in f:
                w = line.split('\t', 1)[0]
                for s in stems:
                    if w.startswith(s) and len(w) - len(s) <= 4 and len(found[s]) < 3 and w not in found[s]:
                        found[s].append(w)
    for s in stems:
        words.extend(found[s] or [s])
    return words


def features(path):
    return mfcc(path)


def probe(word, stress, tmp, pool):
    ref = os.path.join(tmp, 'apple.wav')
    apple(word, ref)
    cands = readings(word, stress)
    paths = []
    for k, (_, ph) in enumerate(cands):
        for seed in SEEDS:
            path = os.path.join(tmp, f'{k}-{seed}.wav')
            render(ph, seed, path)
            paths.append(path)
    feats = pool.map(features, [ref] + paths)
    rows = []
    for k, (label, ph) in enumerate(cands):
        mine = feats[1 + k * len(SEEDS):1 + (k + 1) * len(SEEDS)]
        dist = sum(dtw(feats[0], f) for f in mine) / len(mine)
        floor = dtw(mine[0], mine[1])
        rows.append((dist, floor, label, ph))
    rows.sort()
    best = rows[0]
    pattern = lambda row: row[2].replace('_', '')
    other = next((r for r in rows if pattern(r) != pattern(best)), None)
    return best, other


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    assets_copy()
    atexit.register(shutil.rmtree, ASSETS, ignore_errors=True)
    if args == ['--list']:
        args = listed()
    words = []
    for a in args:
        word, _, own = a.lower().partition('+')
        if not all(('а' <= ch <= 'я') or ch == 'ё' for ch in word):
            sys.exit(f'{word}: one Russian word, letters only')
        words.append((word, int(own) if own else None))
    for tool in (BIN, PHONEMES):
        if not os.path.isfile(tool):
            sys.exit(f'{tool} is not built: make')
    stresses = stress_dictionary([w for w, own in words if own is None])
    with multiprocessing.Pool() as pool:
        with tempfile.TemporaryDirectory() as tmp:
            for word, own in words:
                stress = own if own is not None else stresses.get(word)
                if stress is None:
                    print(f'{word:24s} not in stress-ru.txt: give it as {word}+N (the number of its stressed vowel)')
                    continue
                best, other = probe(word, stress, tmp, pool)
                gap = other[0] - best[0] if other else float('nan')
                excess = best[0] - best[1]
                if gap < 3.0 and excess > 2.0:
                    verdict = 'not sure'
                elif any(word[i] == 'е' and i in hardenable(word) for i, ch in enumerate(best[2]) if ch == 'э'):
                    verdict = 'hard: э'
                else:
                    verdict = 'soft: е'
                print(f'{word:24s} {best[2]:8s} {best[3]:40s} dist {best[0]:5.2f}  floor {best[1]:5.2f}  '
                      f'excess {excess:5.2f}  gap {gap:5.2f}  {verdict}')
                sys.stdout.flush()


if __name__ == '__main__':
    main()
