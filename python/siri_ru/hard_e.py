"""е said as э: `assets/hard-e-ru.txt`, the words and stems in which the voice does it.

Russian softens the consonant before е, and the letter-to-sound rules do the same (те́сто,
де́ло, ме́ра).  A word taken from another language may keep the consonant hard and say its е
as э instead: моде́ль is модэ́ль, секс is сэкс, се́ксуально is сэксуально.  Which words do is no
rule - те́ст, but те́сто; стенд, but сте́пень - so they are listed in
`assets/hard-e-ru.txt`.  That file comes with siri-ru and is yours to edit, like the stress
overrides; what Apple's own voice does was measured for it (see its head).

One entry per line, written as it sounds: э where the е is said [э], the rest as spelled.
From `#` on a line is a comment.

  сэкс-      a stem: every word that begins with it, whatever follows (се́кс,
             се́ксуально, сексоло́г)
  тэмп       a word: this word form alone (те́мп, but температу́ра)

An entry written without any э (модель-) says every е of it as э.  A word that matches has
its е turned into э before the letter-to-sound rules run, so the consonant in front stays
hard and the vowel is what the rules make of э: E under the stress, I elsewhere (модэль ->
"m ^ d E L", сэксуально -> "s I k s J a L n @").  An entry and a word are compared as if
both were written with е throughout, so the э of an entry goes with a real э of the word
too (экспрэс-: экспре́сс, экспресси́вный); only an е is said as э.

What the voice does is word by word, so a stem is only safe where every word that begins
with it is said the same way: моде́ль and моде́ли are hard, модели́ровать is not, and those
are single words in the list.  A stem is looked for at the beginning of a word only: секс
is hard, but in гетеросексуа́льный the voice says it soft.
"""

from __future__ import annotations

import sys
from pathlib import Path

from . import assets

FILE_NAME = "hard-e-ru.txt"


def _is_ru_vowel(c: str) -> bool:
    return c in "аеёиоуыэюя"


def _is_ru_letter(c: str) -> bool:
    return "а" <= c <= "я" or c == "ё"


class Dict:
    """The list: word forms and stems with the positions of the letters said as э, the stems
    longest first."""

    def __init__(self, words: dict[str, list[int]], stems: list[tuple[str, list[int]]], entries: int, path: Path):
        self.words = words
        self.stems = stems
        self.entries = entries
        self.path = path

    def get(self, word: str) -> list[int]:
        """The positions of the letters of `word` that are said as э: a word before any stem,
        and of the stems the longest that the word begins with.  An entry is compared with
        the word as if both were written with е throughout, so its э goes with a real э of
        the word (экспресс, поэтесса) as well as with an е - and only an е is said as э."""
        if "э" not in word:
            hit = self.words.get(word)
            if hit is not None:
                return hit
            for stem, hard in self.stems:
                if word.startswith(stem):
                    return hard
            return []
        letters = list(word)
        key = "".join("е" if c == "э" else c for c in letters)

        def only_e(hard: list[int]) -> list[int]:
            return [i for i in hard if i < len(letters) and letters[i] == "е"]

        hit = self.words.get(key)
        if hit is not None:
            return only_e(hit)
        for stem, hard in self.stems:
            if key.startswith(stem):
                return only_e(hard)
        return []


def _parse_entry(entry: str) -> tuple[bool, str, list[int]]:
    lower = entry.lower()
    stem, body = (True, lower[:-1]) if lower.endswith("-") else (False, lower)
    chars = list(body)
    if not chars:
        raise ValueError("there is nothing in front of the hyphen")
    for c in chars:
        if not _is_ru_letter(c):
            raise ValueError(f"'{c}' is not a Russian letter (a stem ends in one hyphen)")
    # without any э every е is said as э
    marked = [i for i, c in enumerate(chars) if c == "э"]
    if not marked:
        hard = [i for i, c in enumerate(chars) if c == "е"]
    else:
        hard = marked
    if not any(c == "е" or (c == "э" and i > 0 and not _is_ru_vowel(chars[i - 1])) for i, c in enumerate(chars)):
        raise ValueError("there is no е in it that could be said as э: an э after a hard consonant is what the rules read anyway")
    letters = "".join("е" if c == "э" else c for c in chars)
    return stem, letters, hard


def parse(text: str, path: Path) -> Dict:
    words: dict[str, list[int]] = {}
    stems: list[tuple[str, list[int]]] = []
    entries = 0
    for n, line in enumerate(text.splitlines()):
        body = line.split("#", 1)[0].strip()
        if not body:
            continue
        fields = body.split()
        entry = fields[0]
        path_s = str(path)

        def bad(what: str) -> ValueError:
            return ValueError(f"{path_s}: line {n + 1} ({entry}): {what}")

        if len(fields) > 1:
            raise bad(f"one entry per line, and a comment starts with # ('{fields[1]}' does not)")
        try:
            stem, letters, hard = _parse_entry(entry)
        except ValueError as e:
            raise bad(str(e)) from None
        entries += 1
        if stem:
            for i, (s, _) in enumerate(stems):
                if s == letters:
                    stems[i] = (letters, hard)
                    break
            else:
                stems.append((letters, hard))
        else:
            words[letters] = hard
    stems.sort(key=lambda s: len(s[0]), reverse=True)
    return Dict(words, stems, entries, Path(path))


_DICT: list[Dict | None] | None = None


def positions(word: str) -> list[int]:
    """The positions (in letters, from 0) of the е of `word` (lower case, letters only) that
    are said as э.  Empty for a word that is not listed.  The file is read once, by the
    first word that asks."""
    d = _dict()
    return [] if d is None else d.get(word)


def load() -> tuple[Path, int]:
    """(path, number of entries) of the list, reading it first if necessary.  Unlike the
    stress dictionary it has to be there, so a missing or malformed file is an error."""
    if _DICT is not None and _DICT[0] is not None:
        d = _DICT[0]
        return d.path, d.entries
    d = read()
    return d.path, d.entries


def _dict() -> Dict | None:
    global _DICT
    if _DICT is None:
        _DICT = [None]
    if _DICT[0] is None:
        try:
            _DICT[0] = read()
        except (OSError, ValueError) as e:
            print(f"Warning: ignoring the е as э list, {e}", file=sys.stderr)
    return _DICT[0]


def read() -> Dict:
    path = assets.hard_e()
    text = path.read_text(encoding="utf-8")
    d = parse(text, path)
    global _DICT
    _DICT = [d]
    return d
