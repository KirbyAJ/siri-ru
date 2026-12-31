"""е said as ё: text written by language models spells ё with е (надежный, пошел, поет,
трех), and the rules would read it as written.  This module asks the stress dictionary
which е is really a ё; the exceptions are the user's, in
`assets/e-to-yo-ru-overrides.txt`.

Language models write ё as е everywhere: надежный, черный, пошел, поет, дешевый, трех.
Read as written, that is надЕжный instead of надЁжный.  Whether an е is really a ё is not
in the spelling, but it is in the stress dictionary: it holds the ё-reading of the word
(надёжный) and usually the е-spelling beside it (надежный), written the way the models
write it and with the same stress.  So a word with е, and no ё, is said with ё

  at the one е whose ё-variant the dictionary has (надежный -> надёжный, ее -> её),
  when the word itself is not in the dictionary, or carries its own stress on the same
  vowel as the variant (поет = поёт, трехсот = трёхсот): then the е is only another way
  to spell that ё.

The е that stays unstressed in its own reading (поднесено, решено, села - сёла, текло,
узнает) does not agree and stays as written - that е is how an unstressed ё is written,
and a word whose readings differ in stress besides (берег - берёг) is another word.
Words whose readings differ only in ё (все - всё, осел - осёл, вес - вёз, сел - сёл,
ель - ёль) agree, so they are kept by the list below.  The list is
`assets/e-to-yo-ru-overrides.txt`, yours to edit like the stress overrides and
hard-e-ru.txt, and it decides before the rule:

  все         written with е: this word form stays as written (все, вес, сел, осел, ель)
  счёт        written with ё: this word form is said with its ё, however the rule reads
              it (четвёртую, чёрных: the dictionary stresses their е-forms wrongly)
  трёх-       a stem written with ё: every word that begins with it is said with its ё
              (трехкомнатный -> трёхкомнатный), also where the dictionary has neither
              spelling

From `#` on a line is a comment.  Capitals are fine.  The rule needs the stress
dictionary (`stress-ru.txt`); without it only the list decides.  What the voice itself
does with the words written through е was measured against Apple's own `say`
(`tools/apple_says_yo.py`): it says надёжный for надежный as well, and keeps все, осел
and вес with their е.
"""

from __future__ import annotations

import sys
from pathlib import Path

from . import assets, stress_dict

FILE_NAME = "e-to-yo-ru-overrides.txt"


def _is_ru_letter(c: str) -> bool:
    return "а" <= c <= "я" or c == "ё"


class List:
    """The list: which words stay as written, which are said with their ё whatever the rule
    says, and which stems do the same for every word that begins with them."""

    def __init__(self, words: dict[str, str | None], stems: list[tuple[str, str]], entries: int, path: Path):
        # a word as written with е, and how it is said: None stays as written (все), a
        # string is said with the ё of the entry (счёт)
        self.words = words
        # the stems, as written with е for matching and with ё for saying; longest first
        self.stems = stems
        self.entries = entries
        self.path = path

    def word(self, word: str) -> tuple[str | None] | None:
        """How the word is said: `None` - the list does not have the word, `(None,)` - as
        written, `(said,)` - with the ё of the entry."""
        said = self.words.get(word, _MISSING)
        return None if said is _MISSING else (said,)

    def stem(self, word: str) -> tuple[str, str] | None:
        """The longest stem the word begins with, and how it is said: `(the stem as written,
        the stem with its ё)`.  A stem catches even the bare word itself (трёх- catches
        трех) and never a word it does not begin."""
        for stem, said in self.stems:  # the longest first
            if word.startswith(stem):
                return stem, said
        return None


_MISSING = object()


def _parse_entry(entry: str) -> tuple[bool, str, str | None]:
    """One line of the file: `(stem, the entry as written with е, how it is said)` - `None`
    keeps the word as written, a string is the entry with its ё."""
    lower = entry.lower()
    stem, body = (True, lower[:-1]) if lower.endswith("-") else (False, lower)
    chars = list(body)
    if not chars:
        raise ValueError("there is nothing in front of the hyphen")
    for c in chars:
        if not _is_ru_letter(c):
            raise ValueError(f"'{c}' is not a Russian letter (a stem ends in one hyphen)")
    # the entry is written the way it is said: ё says ё, е keeps е
    written = "".join("е" if c == "ё" else c for c in chars)
    if "ё" in chars:
        return stem, written, body
    if stem:
        raise ValueError("a stem has to be written with ё: a stem with е would catch the words it must leave alone")
    if "е" not in written:
        raise ValueError("there is no е in it: a word is written with е to keep it as written, with ё to say it with ё")
    return False, written, None


def parse(text: str, path: Path) -> List:
    words: dict[str, str | None] = {}
    stems: list[tuple[str, str]] = []
    entries = 0
    for n, line in enumerate(text.splitlines()):
        body = line.split("#", 1)[0].strip()
        if not body:
            continue
        fields = body.split()
        entry = fields[0]

        def bad(what: str) -> ValueError:
            return ValueError(f"{path}: line {n + 1} ({entry}): {what}")

        if len(fields) > 1:
            raise bad(f"one entry per line, and a comment starts with # ('{fields[1]}' does not)")
        try:
            stem, written, said = _parse_entry(entry)
        except ValueError as e:
            raise bad(str(e)) from None
        entries += 1
        if stem:
            for i, (s, _) in enumerate(stems):
                if s == written:
                    stems[i] = (written, said or "")
                    break
            else:
                stems.append((written, said or ""))
        else:
            words[written] = said
    stems.sort(key=lambda s: len(s[0]), reverse=True)
    return List(words, stems, entries, Path(path))


_LIST: list[List | None] | None = None


def fix(word: str) -> str:
    """The word, said with ё where the list or the stress dictionary says so: надежный ->
    надёжный, все stays все.  `word` is lower case, letters only.  A word without е, and a
    word the list keeps, comes back unchanged.  The stress dictionary is asked only for a
    word the list does not decide; without it (`stress-ru.txt`) only the list decides."""
    if "е" not in word:
        return word
    lst = _list()
    if lst is not None:
        decided = lst.word(word)
        if decided is not None:
            return word if decided[0] is None else decided[0]
        hit = lst.stem(word)
        if hit is not None:
            # the stem as it is said, and the rest of the word as it is written
            stem, said = hit
            return said + word[len(stem):]
    # the rule: the one е whose ё-variant the dictionary has.  Where two е have a variant,
    # neither is forced (всеобъемлющий has one, железобетонный has none).
    hit: tuple[int, int] | None = None  # index of the е, stress of the variant
    hits = 0
    for i, c in enumerate(word):
        if c != "е":
            continue
        found = stress_dict.lookup(word[:i] + "ё" + word[i + 1:])
        if found is not None:
            hits += 1
            if hits > 1:
                return word
            hit = (i, found[0])
    if hit is None:
        return word
    i, said_stress = hit
    # The word's own reading, when the dictionary has it, has to carry its stress on the
    # same vowel as the variant (поет = поёт, трехсот = трёхсот): then the е is only
    # another way to spell that ё.  An е stressed elsewhere is how an unstressed ё is
    # written (поднесено, села - сёла), or the word is another word (берег - берёг), and
    # it stays as written.
    own = stress_dict.lookup(word)
    if own is not None and own[0] != said_stress:
        return word
    return word[:i] + "ё" + word[i + 1:]


def load() -> tuple[Path, int]:
    """(path, number of entries) of the list, reading it first if necessary.  Unlike the
    stress dictionary it has to be there, so a missing or malformed file is an error."""
    if _LIST is not None and _LIST[0] is not None:
        lst = _LIST[0]
        return lst.path, lst.entries
    lst = read()
    return lst.path, lst.entries


def _list() -> List | None:
    global _LIST
    if _LIST is None:
        _LIST = [None]
    if _LIST[0] is None:
        try:
            _LIST[0] = read()
        except (OSError, ValueError) as e:
            print(f"Warning: ignoring the е as ё list, {e}", file=sys.stderr)
    return _LIST[0]


def read() -> List:
    path = assets.e_to_yo()
    text = path.read_text(encoding="utf-8")
    lst = parse(text, path)
    global _LIST
    _LIST = [lst]
    return lst
