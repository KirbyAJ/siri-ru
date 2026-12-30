#!/usr/bin/env python3
"""What Apple's `say` makes of the е of a word that might be ё: does the voice say [е] or [ё].

    python3 tools/apple_says_yo.py надежный черный пошел
    python3 tools/apple_says_yo.py --file words.txt

On a Mac whose Russian voice for `say` is Siri's, `say` speaks with the very voice siri-ru
runs when called without parameters (the system default, Siri's while Siri's language is
Russian; `say -v Yelena` is another voice that only shares the name), so Apple's recording
of a word written with е can be compared with our rendering of every candidate reading: the
word respelled with ё at some of its е.  The nearest candidate is what the voice said.

The distance is the mean cost of the time-warped path between the MFCC sequences (see
apple_says.py, whose machinery this reuses).  `floor` is the noise floor - two renderings of
the same phonemes that differ only in the vocoder's seed.  `excess` = dist - floor: 0 to 2
means the voice said exactly that, 5 or more only the best of what was tried.  `gap` is the
distance to the nearest candidate with the ё at other letters: how sure the answer is.

Candidates are rendered with the stress marked, taken from the ё-reading of the word in
stress-ru.txt, else from the е-reading (the two spellings share the vowel slots).  The
е/ё-forcing rule of the front-end is out of the way here: the copy of the assets the
candidates are rendered with has no stress dictionary, so the rule has nothing to ask, and
an empty e-to-yo-ru-overrides.txt.

A word is given as `слово`, or `слово+N` with the number of its stressed vowel.  Python 3,
`say`, and the release build (`make`); nothing else.
"""

import multiprocessing
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import apple_says as A  # noqa: E402

ROOT = A.ROOT
REAL_ASSETS = A.REAL_ASSETS

# ---------------------------------------------------------------- the stress marks


def stress_of(word):
    """Stress index of the word from assets/stress-ru.txt, the ё-reading first."""
    for w in (word.replace('е', 'ё'), word):
        if w in STRESS:
            return int(STRESS[w])
    return None


def load_stress():
    global STRESS
    STRESS = {}
    with open(os.path.join(REAL_ASSETS, 'stress-ru.txt'), encoding='utf-8') as f:
        for line in f:
            w, tab, rest = line.partition('\t')
            if tab:
                STRESS[w] = rest.split()[0]


# ---------------------------------------------------------------- the candidates


def yo_positions(word):
    return [i for i, ch in enumerate(word) if ch == 'е']


def candidates(word, stress):
    """[(label, phonemes)] of the word with every choice of its е read as ё.  The label has
    ё at the positions that could be read either way, `_` elsewhere."""
    positions = yo_positions(word)
    k = len(positions)
    subsets = [[positions[b] for b in range(k) if mask >> b & 1] for mask in range(1 << k)] if k <= 2 else \
        [[]] + [[p] for p in positions] + [positions]
    spelled, labels = [], []
    for yo in subsets:
        s = ''.join('ё' if i in yo else ch for i, ch in enumerate(word))
        spelled.append(A.with_stress(s, stress))
        labels.append(''.join('ё' if i in yo else 'е' if i in positions else '_' for i in range(len(word))))
    return list(dict.fromkeys(zip(labels, A.front_end(spelled))))


# ---------------------------------------------------------------- the assets copy


def assets_copy():
    """The assets as the candidates are rendered: without the stress dictionary, so the
    е/ё rule has nothing to ask, and with an empty e-to-yo-ru-overrides.txt."""
    A.ASSETS = tempfile.mkdtemp(prefix='siri-ru-apple-yo-')
    for name in ('voice', 'stress-ru-overrides.txt', 'hard-e-ru.txt'):
        if os.path.exists(os.path.join(REAL_ASSETS, name)):
            os.symlink(os.path.join(REAL_ASSETS, name), os.path.join(A.ASSETS, name))
    open(os.path.join(A.ASSETS, 'e-to-yo-ru-overrides.txt'), 'w').close()


def probe(word, stress, tmp, pool):
    ref = os.path.join(tmp, 'apple.wav')
    A.apple(word, ref)
    cands = candidates(word, stress)
    paths = []
    for k, (_, ph) in enumerate(cands):
        for seed in A.SEEDS:
            path = os.path.join(tmp, f'{k}-{seed}.wav')
            A.render(ph, seed, path)
            paths.append(path)
    feats = pool.map(A.features, [ref] + paths)
    rows = []
    for k, (label, ph) in enumerate(cands):
        mine = feats[1 + k * len(A.SEEDS):1 + (k + 1) * len(A.SEEDS)]
        dist = sum(A.dtw(feats[0], f) for f in mine) / len(mine)
        floor = A.dtw(mine[0], mine[1])
        rows.append((dist, floor, label, ph))
    rows.sort()
    best = rows[0]
    pattern = lambda row: row[2].replace('_', '')
    other = next((r for r in rows if pattern(r) != pattern(best)), None)
    gap = other[0] - best[0] if other else float('nan')
    excess = best[0] - best[1]
    if gap < 3.0 and excess > 2.0:
        verdict = 'not sure'
    else:
        yo_at = [i for i, ch in enumerate(best[2]) if ch == 'ё']
        verdict = f'ё at {yo_at}' if yo_at else 'е as written'
    return best, gap, verdict


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    if args[0] == '--file':
        with open(args[1], encoding='utf-8') as f:
            args = [line.split('#')[0].strip() for line in f]
        args = [a for a in args if a]
    words = []
    for a in args:
        word, _, own = a.lower().partition('+')
        if not all(('а' <= ch <= 'я') or ch == 'ё' for ch in word):
            sys.exit(f'{word}: one Russian word, letters only')
        words.append((word, int(own) if own else None))
    for tool in (A.BIN, A.PHONEMES):
        if not os.path.isfile(tool):
            sys.exit(f'{tool} is not built: make')
    assets_copy()
    load_stress()
    with __import__('multiprocessing').Pool() as pool:
        with tempfile.TemporaryDirectory() as tmp:
            for word, own in words:
                stress = own if own is not None else stress_of(word)
                if stress is None:
                    print(f'{word:24s} not in stress-ru.txt: give it as {word}+N (the number of its stressed vowel)')
                    continue
                best, gap, verdict = probe(word, stress, tmp, pool)
                print(f'{word:24s} {best[2]:10s} {best[3]:36s} dist {best[0]:5.2f}  floor {best[1]:5.2f}  '
                      f'excess {best[0] - best[1]:5.2f}  gap {gap:5.2f}  {verdict}')
                sys.stdout.flush()


if __name__ == '__main__':
    main()
