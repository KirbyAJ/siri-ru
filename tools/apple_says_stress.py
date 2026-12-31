#!/usr/bin/env python3
"""What Apple's `say` makes of the stress of a word: which vowel it stresses.

    python3 tools/apple_says_stress.py обед стоит
    python3 tools/apple_says_stress.py --overrides     # every word of assets/stress-ru-overrides.txt
    python3 tools/apple_says_stress.py --check обед стоит
    python3 tools/apple_says_stress.py --check-file words.txt
    python3 tools/apple_says_stress.py --yo ...         # the е as е and as ё in the candidates too

On a Mac whose Russian voice for `say` is Siri's, `say` without `-v` speaks with the very voice
siri-ru runs, so Apple's recording of a word can be compared with our rendering of every
candidate reading: the word with each of its vowels stressed in turn, the stress marked in the
text so that no stress file decides anything there.  The nearest candidate is the stress the
voice gave the word.

The candidates are rendered as the front-end reads the word, its е/ё rule included.  A word
whose е the voice says otherwise than our rule does (гнезда: the voice says е, our list ё) is
far from every candidate then, and its stress is not to be read off that.  With --yo the
candidates also spell each е as ё, on a copy of the assets where the rule decides nothing, and
the nearest reading of each stress stands for it.

The distance is the mean cost of the time-warped path between the MFCC sequences (see
apple_says.py, whose machinery this reuses).  `floor` is the noise floor: two renderings of the
same phonemes that differ only in the vocoder's seed.  `excess` = dist - floor: 0 to 2 means the
voice said exactly that, 5 or more only the best of what was tried.  `gap` is the distance to
the nearest other stress: how sure the answer is.

`dict` is what the front-end makes of the word left unmarked, on a copy of the assets whose
stress-ru-overrides.txt is empty: the dictionary, else the suffix rules - what siri-ru would say
without the word's line.  `now` is what it makes of it as things are.  With --overrides every
line of the real file gets its verdict:

    keep      the line carries the voice's stress, and without it the word would be said otherwise
    remove    without the line the word is said as the voice says it: the line is what is wrong
    fix to N  neither the line nor the dictionary gives the voice's stress: the line should say N
    unsure    the voice's stress is not clear from the recording (gap < 3 and excess > 2)
    other     the line carries the voice's stress and so does the dictionary: the line changes
              nothing (a word of the measured table RU_LEXICON, or one the dictionary agrees on)

A line is only removed when the word without it matches Apple's recording; otherwise it stays,
with the voice's stress.  --check and --check-file hold the words up against the voice as things
are, after the file was changed: every word should come out `ok`.

A word is given as `слово`.  Python 3, `say`, and the release build (`make`); nothing else.
"""

import atexit
import multiprocessing
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import apple_says as A  # noqa: E402

ROOT = A.ROOT
REAL_ASSETS = A.REAL_ASSETS
OVERRIDES = os.path.join(REAL_ASSETS, 'stress-ru-overrides.txt')
# one worker per core: each word is a job of its own, `say` and the renders of different words
# run at the same time
WORKERS = os.cpu_count() or 2


# ---------------------------------------------------------------- the overrides file


def overrides_lines():
    """[(word, index)] of assets/stress-ru-overrides.txt, in the order of the file."""
    lines = []
    with open(OVERRIDES, encoding='utf-8') as f:
        for line in f:
            body = line.split('#')[0].split()
            if body:
                lines.append((body[0].lower(), int(body[1])))
    return lines


def clean_assets():
    """The assets as the dictionary's reading is taken: stress-ru-overrides.txt is empty,
    everything else (the voice, the dictionary, hard-e-ru.txt, e-to-yo-ru-overrides.txt) is
    the real one."""
    assets = _copy(prefix='clean', keep=('voice', 'stress-ru.txt', 'hard-e-ru.txt', 'e-to-yo-ru-overrides.txt'))
    open(os.path.join(assets, 'stress-ru-overrides.txt'), 'w').close()
    return assets


def bare_assets():
    """The assets as the candidates are rendered with --yo: no stress dictionary, so the е/ё
    rule of the front-end has nothing to ask, and an empty e-to-yo-ru-overrides.txt - every е
    of a candidate is read as written unless the candidate spells it ё."""
    assets = _copy(prefix='bare', keep=('voice', 'hard-e-ru.txt'))
    for name in ('stress-ru-overrides.txt', 'e-to-yo-ru-overrides.txt'):
        open(os.path.join(assets, name), 'w').close()
    return assets


def _copy(prefix, keep):
    assets = tempfile.mkdtemp(prefix=f'siri-ru-apple-stress-{prefix}-')
    for name in keep:
        if os.path.exists(os.path.join(REAL_ASSETS, name)):
            os.symlink(os.path.join(REAL_ASSETS, name), os.path.join(assets, name))
    return assets


# ---------------------------------------------------------------- one word


def n_vowels(word):
    return sum(ch in A.VOWELS for ch in word)


def yo_patterns(word):
    """The choices of the word's е to read as ё: every one when there are at most two, else
    none, each, and all (as apple_says_yo.py does)."""
    pos = [i for i, ch in enumerate(word) if ch == 'е']
    if len(pos) <= 2:
        return [tuple(p for b, p in enumerate(pos) if mask >> b & 1) for mask in range(1 << len(pos))]
    return [()] + [(p,) for p in pos] + [tuple(pos)]


def candidates(word, yo):
    """[(stress, spelled)]: the word with each of its vowels stressed in turn, the stress
    marked; with --yo also with each choice of its е read as ё.  The ё sits in the е's vowel
    slot, so the stress index is the same either way."""
    out = []
    for pattern in (yo_patterns(word) if yo else [()]):
        spelled = ''.join('ё' if i in pattern else ch for i, ch in enumerate(word))
        out.extend((k, A.with_stress(spelled, k)) for k in range(n_vowels(spelled)))
    return out


def measure(job):
    """The measurements of one word, done in a worker process (see `report` for the fields).
    `bare` is the assets copy of --yo, else None."""
    word, own, clean, bare = job
    with tempfile.TemporaryDirectory() as tmp:
        ref = os.path.join(tmp, 'apple.wav')
        A.apple(word, ref)
        # every stress of the word, marked in the text: the candidates.  With --yo each choice
        # of its е as ё too, on a copy where the front-end's е/ё rule decides nothing
        A.ASSETS = bare or clean
        cands = candidates(word, bare is not None)
        phs = A.front_end([s for _, s in cands])
        cand_feats = []
        for k, ph in enumerate(phs):
            mine = []
            for seed in A.SEEDS:
                path = os.path.join(tmp, f'{k}-{seed}.wav')
                A.render(ph, seed, path)
                mine.append(A.features(path))
            cand_feats.append(mine)
        # what the front-end makes of the word left unmarked: without the line (the clean
        # copy), and as things are (the real assets).  Rendered only when that is no candidate
        A.ASSETS = clean
        ph_dict = A.front_end([word])[0]
        A.ASSETS = REAL_ASSETS
        ph_now = A.front_end([word])[0]
        own_feats = {}
        for label, ph in (('dict', ph_dict), ('now', ph_now)):
            if ph not in phs:
                own_feats[label] = []
                for seed in A.SEEDS:
                    path = os.path.join(tmp, f'{label}-{seed}.wav')
                    A.render(ph, seed, path)
                    own_feats[label].append(A.features(path))
        f_ref = A.features(ref)
    rows = []
    for (stress, spelled), ph, mine in zip(cands, phs, cand_feats):
        dist = sum(A.dtw(f_ref, f) for f in mine) / len(mine)
        rows.append({'stress': stress, 'ph': ph, 'dist': dist, 'floor': A.dtw(mine[0], mine[1]), 'spelled': spelled})
    return report(word, own, rows, ph_dict, ph_now, f_ref, own_feats)


def report(word, own, rows, ph_dict, ph_now, f_ref, own_feats):
    """The measurements of one word: Apple's stress with its certainty, and the readings of
    the front-end without the line (`dict`) and as things are (`now`) - as the number of the
    stressed vowel when that is one of the candidates, else as their own distance.  With
    several candidates per stress (the е as е or as ё) the nearest of a stress stands for it."""
    rows.sort(key=lambda r: r['dist'])
    best = rows[0]
    other = next((r for r in rows if r['stress'] != best['stress']), None)
    gap = other['dist'] - best['dist'] if other else float('nan')
    excess = best['dist'] - best['floor']
    out = {'word': word, 'own': own, 'apple': best['stress'], 'dist': best['dist'], 'excess': excess,
           'gap': gap, 'sure': not (gap < 3.0 and excess > 2.0), 'rows': rows, 'best_ph': best['ph']}
    by_ph = {}
    for r in rows:
        by_ph.setdefault(r['ph'], r)  # the nearest of the candidates with these phonemes
    for label, ph in (('dict', ph_dict), ('now', ph_now)):
        out[label + '_ph'] = ph
        if ph in by_ph:
            r = by_ph[ph]
            out[label], out[label + '_dist'], out[label + '_floor'] = r['stress'], r['dist'], r['floor']
        else:
            mine = own_feats[label]
            out[label] = None
            if mine:
                out[label + '_dist'] = sum(A.dtw(f_ref, f) for f in mine) / len(mine)
                out[label + '_floor'] = A.dtw(mine[0], mine[1])
            else:
                out[label + '_dist'] = out[label + '_floor'] = None
    return out


def _as_apple(m, label):
    """Whether the reading `label` of the word is said as Apple says it: it is the voice's
    own candidate, or its rendering is at its noise floor and no farther from Apple's
    recording than that candidate.  The stress alone does not decide it - the same stress
    with another vowel (е where the voice says ё) is another reading."""
    if m[label + '_ph'] == m['best_ph']:
        return True
    dist, floor = m[label + '_dist'], m[label + '_floor']
    return dist is not None and dist - floor <= 2.0 and dist <= m['dist'] + 1.0


def verdict(m):
    """What to do with the word's line of the overrides, from its measurements.  A word whose
    readings all collapse into one (an irregular of the front-end) has no gap to read, but
    the dictionary's rendering is still held against the voice's."""
    if not m['sure'] and m['dict_ph'] != m['best_ph']:
        return 'unsure'
    as_apple = _as_apple(m, 'dict')
    if m['apple'] != m['own']:
        return 'remove' if as_apple else f"fix to {m['apple']}"
    return 'other' if as_apple else 'keep'


def checked(m):
    """Whether the word, said as things are, is said as Apple's voice says it."""
    if m['now_ph'] == m['best_ph']:
        return 'ok'
    if not m['sure']:
        return 'unsure'
    return 'ok' if _as_apple(m, 'now') else f"DIFFERS: the voice stresses vowel {m['apple']}"


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    for tool in (A.BIN, A.PHONEMES):
        if not os.path.isfile(tool):
            sys.exit(f'{tool} is not built: make')
    yo = '--yo' in args
    args = [a for a in args if a != '--yo']
    assets = clean_assets()
    bare = bare_assets() if yo else None
    atexit.register(shutil.rmtree, assets, ignore_errors=True)
    if bare:
        atexit.register(shutil.rmtree, bare, ignore_errors=True)
    mode = 'words'
    if args == ['--overrides']:
        mode, jobs = 'overrides', [(w, k, assets, bare) for w, k in overrides_lines()]
    else:
        if args[0] == '--check':
            args, mode = args[1:], 'check'
        elif args[0] == '--check-file':
            with open(args[1], encoding='utf-8') as f:
                args = [line.split('#')[0].split()[0] for line in f if line.split('#')[0].split()]
            mode = 'check'
        lines = dict(overrides_lines())
        jobs = []
        for a in args:
            word = a.lower()
            if not all(('а' <= ch <= 'я') or ch == 'ё' for ch in word):
                sys.exit(f'{word}: one Russian word, letters only')
            jobs.append((word, lines.get(word) if mode == 'check' else None, assets, bare))
    done = 0
    results = []
    reading = lambda m, label: str(m[label]) if m[label] is not None else '[' + m[label + '_ph'].replace(' # . ~', '') + ']'
    with multiprocessing.Pool(WORKERS) as pool:
        for m in pool.imap(measure, jobs):
            done += 1
            results.append(m)
            if mode == 'words':
                print(f"{m['word']}  now {m['now_ph']}  dict {m['dict_ph']}")
                for r in m['rows']:
                    said = f"  {r['spelled']:16s}" if yo else ''
                    print(f"    stress {r['stress']}: dist {r['dist']:5.2f}  floor {r['floor']:5.2f}  "
                          f"excess {r['dist'] - r['floor']:5.2f} {said} {r['ph']}")
            elif mode == 'check':
                line = f"line {m['own']}  " if m['own'] is not None else ''
                print(f"{m['word']:16s} {line}apple {m['apple']}  dist {m['dist']:5.2f}  excess {m['excess']:5.2f}  "
                      f"gap {m['gap']:5.2f}  now {reading(m, 'now'):16s} {checked(m)}")
            else:
                print(f"{m['word']:16s} line {m['own']}  apple {m['apple']}  dist {m['dist']:5.2f}  "
                      f"excess {m['excess']:5.2f}  gap {m['gap']:5.2f}  dict {reading(m, 'dict'):16s} "
                      f"now {reading(m, 'now'):16s} {verdict(m)}")
            sys.stdout.flush()
            if done % 50 == 0:
                print(f'-- {done} of {len(jobs)}', file=sys.stderr, flush=True)
    print()
    if mode == 'check':
        bad = [m for m in results if checked(m) != 'ok']
        print(f"{len(results) - len(bad)} of {len(results)} words are said as Apple's voice says them")
        for m in bad:
            print(f"    {m['word']:16s} apple {m['apple']}  now {reading(m, 'now'):16s} {checked(m)}")
    elif mode == 'overrides':
        for v in ('remove', 'other', 'unsure'):
            words = [m['word'] for m in results if verdict(m) == v]
            print(f'{v} ({len(words)}): {" ".join(words)}')
        words = [(m['word'], verdict(m)) for m in results if verdict(m).startswith('fix')]
        print(f"fix ({len(words)}): {' '.join(w + ' ' + v for w, v in words)}")
        print(f"keep ({sum(verdict(m) == 'keep' for m in results)})")


if __name__ == '__main__':
    main()
