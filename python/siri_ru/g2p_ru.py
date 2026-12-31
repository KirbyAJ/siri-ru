"""Russian text to the phonemes of Siri's Russian voice.

Alphabet = the `phone_map` of the Siri Yelena / Aleksei assets (Nuance Vocalizer's
"Milena" internal phone set), decoded from the tables shipped with the voice
(`phonmap_rur_milena` in clc_rur_milena_cfg3.dat, `uselect_milena_full.dat`, `phbk`):

  vowels     a  A  e  E  i  y  $  ^  I  @  o  O  u  U  J  Y      (H: see below)
  consonants hard  p b t d k g f v s z x m n l r h(ɣ)  Z(ж) S(ш) c(ц)
             soft  P B T D K G F V C w X M N L R        Q(ч) W(щ)  j(й)

Which symbol a vowel gets is allophonic.  The rules below were derived by matching
Apple's own audio (about 1,900 words synthesised by Siri and compared frame by frame):

  stressed    а -> a, or A after a soft consonant      о -> o     ё -> O     э -> E
              е -> e, or E after ж ш ц                 и -> i, or y after ж ш
              ы -> y                                   у -> u, or U after a soft consonant
  unstressed  о/а -> ^ directly before the stress, @ elsewhere
              е/и -> $ after a soft consonant; I after ж ш ц, or word-initially right
                     before the stress (извините)
              я -> y after a soft consonant, $ after a hard one, I word-finally
              ы -> I                  у/ю -> J after a hard consonant, Y after a soft one
              е/я/ю right behind another vowel keep only their /j/ (делает -> "j t")
              word-final е/я after a vowel or й are a plain "I" with no /j/ at all
              (большое -> "o I", новая -> "@ I"), and that written й is silent
  consonants  soften before soft vowels; т/д/с/з/н also before a soft dental or ч/щ
              (идти, жизнь);  voicing assimilates and is lost word-finally
  spelling    doubled с/з/ш/ж/н/р are long (two phones);  -ого/-его -> -ово/-ево;
              -тся/-ться -> -ца;  silent consonants in стл/стн/здн/нтск/нтств;
              сч/зч -> щ;  plural -ете after a vowel drops its final е (делаете)
  е as э      in the words and stems of `assets/hard-e-ru.txt` (моде́ль, се́кс) the е is
              э: the consonant before it stays hard, and it is E or I as that letter is
  е as ё      the е an LLM writes where the voice says ё (надежный, пошел, поет, трех)
              is said with the ё the stress dictionary has for the word; which words
              keep their е (все, осел) and which are said with ё whatever the rule reads
              is `assets/e-to-yo-ru-overrides.txt`

Apple uses `H` for the first vowel of a handful of words (тот, москва); the rules never
produce it, those words sit in the measured table instead.

Stress comes from explicit marks ('+' after a vowel, or U+0301), then the overrides
(`stress-ru-overrides.txt`), ё, and the generated dictionary (`stress-ru.txt`, about 3.2
million forms; see README.md); suffix rules only guess a word none of them has.  A second
table holds measured pronunciations of words the rules do not reproduce.  What is guessed
may be wrong - mark it in the text when it matters.

Token layout mirrors Apple's `neural_adapter` output (verified with the SiriAUSP log):
  words joined by `#`, clause punctuation wrapped as `# , #`, sentence ends `# . ~`:
    "Привет, мир!"  ->  p R $ V e t # , # M i r # ! ~      (no leading `#`)

This is the Python engine's front-end: the rules, the tables and the control flow are the
Rust engine's (`src/g2p_ru.rs`), so a text comes out as the same phonemes.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import e_to_yo, g2p_en, hard_e, stress_dict

SOFT_CONS = "PBTDKGFVCwXMLNRWQj"
VOICED_OBS = "bBgGdDvVzwZh"
VOICELESS_OBS = "pPkKtTfFsCxXSWcQ"

# Prepositions whose last consonant is a voiced obstruent.  Spoken with the word
# after it, it is devoiced only before a voiceless obstruent of that word (в темнице,
# без друга) and keeps its voice everywhere else (в облаках, из дома, под ним), as
# Apple's voice says them (measured against `say`).
KEEPS_VOICE = ("в", "из", "без", "под", "над", "об")

# A chunk is closed at the next punctuation mark once it is this long, and a stretch
# without any mark is cut at a word boundary `CUT_CHUNK` phonemes before that: the
# acoustic model takes 251 phonemes.
LONG_CHUNK = 225
CUT_CHUNK = 244
# A chunk too long for the model is cut back to its last clause mark only when the
# part before the mark is at least this long.
SPLIT_HEAD = 80

_RU_VOWELS = frozenset("аеёиоуыэюя")
_IOTATED = frozenset("еёюя")


# ----------------------------------------------------------------------------
# Text -> chunks
# ----------------------------------------------------------------------------

@dataclass
class RuToken:
    kind: str  # "word" (Cyrillic), "latin" (a word in Latin letters), "punct"
    value: str


def text_to_chunks(text: str, phone_map: dict[str, int]) -> list[list[str]]:
    """Splits normalized text into synthesis chunks, one per sentence (a sentence ends at
    `.`, `!` or `?`; a line break is a word boundary like a space, as in Apple's own
    reading), longer ones at punctuation, each a complete phoneme sequence ending in `~`."""
    toks = tokenize_ru(normalize_ru(text))
    # what every word is spelled like when it is spoken: Cyrillic words as they are,
    # words in Latin letters in Russian letters with their stress marked
    spelled: list[str | None] = []
    for t in toks:
        if t.kind == "word":
            spelled.append(t.value)
        elif t.kind == "latin":
            spelled.append(latin_spelling(t.value))
        else:
            spelled.append(None)

    # pass 1: stress location of every word (needed for clitic reduction in pass 2)
    first_stressed: list[bool] = []
    for w in spelled:
        if w is None:
            continue
        chars, explicit = clean_word(w)
        word = "".join(chars)
        # the е an LLM wrote where ё belongs (надежный -> надёжный); the stress of the
        # corrected word is what the rules read
        word = e_to_yo.fix(word)
        first_stressed.append(ru_stress_index(chars, explicit, word) == 0)

    # pass 2: the phonemes of every word
    wi = 0
    word_phones: list[list[str] | None] = []
    for ti, s in enumerate(spelled):
        if s is None:
            word_phones.append(None)
            continue
        # stress of the next word (None when a boundary follows)
        nxt: bool | None = None
        for s2 in spelled[ti + 1:]:
            if s2 is None:
                break  # punctuation: a boundary
            nxt = first_stressed[wi + 1]
            break
        wi += 1
        word_phones.append([p for p in word_to_ru_phones(s, nxt) if p in phone_map])

    # A preposition is spoken with the word after it, so its last consonant is devoiced
    # only before a voiceless obstruent of that word (в темнице): the word-final devoicing
    # of `word_to_ru_phones` does not know what comes next.
    for ti in range(max(len(toks) - 1, 0)):
        t = toks[ti]
        if t.kind != "word" or t.value.lower() not in KEEPS_VOICE:
            continue
        phones, following = word_phones[ti], word_phones[ti + 1]
        if not phones or not following:
            continue
        last, f = phones[-1], following[0]
        keeps = bool(voice(last)) and not all(c in VOICELESS_OBS for c in f)
        if keeps:
            phones[-1] = voice(last)

    # pass 3: assembly
    chunks: list[list[str]] = []
    cur: list[str] = []
    has_word = False

    def close() -> None:
        nonlocal cur
        if cur:
            cur.append("~")
            chunks.append(cur)
            cur = []

    def push_punct(p: str) -> None:
        if not cur or cur[-1] != "#":
            cur.append("#")
        if p in phone_map:
            cur.append(p)

    # Cuts a chunk that grew too long back to its last clause mark when it can: the text
    # after the mark stays in `cur` and goes on as the next chunk (returns True).
    # Otherwise nothing is moved and the caller ends the chunk where it is.
    def split_at_mark(mark: int | None) -> bool:
        nonlocal cur
        # the head before the mark is long enough to stand alone, and a word follows the mark
        if mark is not None and mark >= SPLIT_HEAD and mark + 2 < len(cur):
            head = cur[:mark + 1] + ["~"]
            chunks.append(head)
            cur = cur[mark + 2:]  # past the `#` that follows the mark
            return True
        return False

    last_mark: int | None = None
    for ti, phones in enumerate(word_phones):
        if phones:  # Some(phones) if !phones.is_empty()
            if has_word and len(cur) + len(phones) + 5 > CUT_CHUNK:
                if split_at_mark(last_mark):
                    has_word = True  # the text after the mark is the chunk going on
                else:
                    push_punct(",")  # the comma that ends an overlong clause
                    close()
                    has_word = False
                last_mark = None
            if has_word and (not cur or cur[-1] != "#"):
                cur.append("#")  # word boundary, or closing `#` of `# , #`
            cur.extend(phones)
            has_word = True
        else:
            if not has_word:
                continue
            t = toks[ti]
            if t.kind != "punct":
                continue
            p = t.value
            push_punct(p)
            if p in ".!?" or len(cur) > LONG_CHUNK:
                close()
                has_word = False
                last_mark = None
            elif p in ",:;":
                last_mark = len(cur) - 1  # the mark just pushed
    if has_word:
        push_punct(".")
        close()
    return chunks


def _is_cyrillic(c: str) -> bool:
    return "\u0400" <= c <= "\u04FF"


def tokenize_ru(s: str) -> list[RuToken]:
    out: list[RuToken] = []
    cur = ""
    for c in s:
        if (c.isascii() and c.isalnum()) or c == "'":
            if c.isascii() and c.isalpha():
                # a word in Latin letters; a Cyrillic word before it is finished here
                if any(_is_cyrillic(x) for x in cur):
                    out.append(RuToken("word", cur))
                    cur = ""
                cur += c
            continue
        if cur and all((x.isascii() and x.isalpha()) or x == "'" for x in cur):
            out.append(RuToken("latin", cur))
            cur = ""
        if _is_cyrillic(c) or c in "\u0301\u00B4":
            cur += c
        elif c == "+" and cur:
            cur += c  # stress mark attached to a word: "молоко+"
        else:
            if cur:
                out.append(RuToken("word", cur))
                cur = ""
            if c in ".,!?;:—–…":
                out.append(RuToken("punct", "," if c in "—–…" else c))
    if cur:
        if all((x.isascii() and x.isalpha()) or x == "'" for x in cur):
            out.append(RuToken("latin", cur))
        else:
            out.append(RuToken("word", cur))
    return out


# Latin names Russians have their own words for; matched as whole words further down,
# never inside another word (OpenAI is not Open + AI)
_NAMES = (
    ("macOS", "макос"),
    ("iPhone", "айфон"),
    ("iPad", "айпад"),
    ("Apple", "эппл"),
    ("Siri", "сири"),
    ("Rust", "раст"),
    ("Linux", "линукс"),
    ("Windows", "виндовс"),
    ("WAV", "вав"),
    ("API", "апи"),
    ("CPU", "процессор"),
    ("GPU", "видеокарта"),
    ("TTS", "тэ тэ эс"),
    ("AI", "искусственный интеллект"),
)


def normalize_ru(text: str) -> str:
    s = (text.replace("\n", " ")  # a line break separates words; only punctuation ends a sentence
            .replace("\r", "")
            # an ellipsis is one pause, like a comma (Apple's `say` pauses 0.26 s there), not
            # the end of a sentence
            .replace("...", " … ")
            .replace(" + ", " плюс ")
            .replace(" - ", " минус ")
            .replace("%", " процентов ")
            .replace("₽", " рублей ")
            .replace("$", " долларов ")
            .replace("&", " и ")
            .replace("=", " равно "))

    # Expand digits to Russian words.  Words in Latin letters stay as they are: the
    # tokenizer hands them to the English front-end, which is how Siri's Russian voices
    # say them - in English, with a Russian accent.
    chars = list(s)
    out: list[str] = []
    i = 0
    while i < len(chars):
        c = chars[i]
        if c.isascii() and c.isdigit():
            start = i
            while i < len(chars) and chars[i].isascii() and chars[i].isdigit():
                i += 1
            num_s = "".join(chars[start:i])
            try:
                n = _parse_u64(num_s)
            except ValueError:
                continue
            out.append(" ")
            out.append(ru_number_to_words(n))
            out.append(" ")
            continue
        # a separator with digits on both sides belongs to a number, not to the sentence:
        # "14.5" -> "четырнадцать точка пять", "2,5" -> "два запятая пять"
        if (c in ".," and i > 0 and i + 1 < len(chars)
                and chars[i - 1].isascii() and chars[i - 1].isdigit()
                and chars[i + 1].isascii() and chars[i + 1].isdigit()):
            out.append(" точка " if c == "." else " запятая ")
            i += 1
            continue
        if c.isascii() and c.isalpha() and not (out and out[-1][-1:].isascii() and out[-1][-1:].isalnum()):
            rest = [x.lower() for x in chars[i:]]
            name = None
            for lat, ru in _NAMES:
                lat_l = [x.lower() for x in lat]
                inside = len(rest) > len(lat_l) and rest[len(lat_l)].isascii() and rest[len(lat_l)].isalnum()
                if not inside and rest[:len(lat_l)] == lat_l:
                    name = (lat, ru)
                    break
            if name is not None:
                lat, ru = name
                out.append(" ")
                out.append(ru)
                out.append(" ")
                i += len(lat)
                continue
        out.append(c)
        i += 1
    return "".join(out)


def _parse_u64(s: str) -> int:
    """What Rust's `str::parse::<u64>` makes of `s`: an error past `u64::MAX`."""
    if not s or not s.isascii() or not s.isdigit():
        raise ValueError(s)
    n = int(s)
    if n > 0xFFFFFFFFFFFFFFFF:
        raise ValueError(s)
    return n


def latin_spelling(word: str) -> str | None:
    """A word in Latin letters, the way Siri's Russian voices say English: with the English
    pronunciation, written in Russian letters and with the stress marked, so that the
    Russian letter-to-sound rules speak it - English with a Russian accent.  The English
    front-end supplies the phonemes; a stressed vowel carries a `:` there."""
    if word.lower() == "the":
        return "з+э"  # the article has its own received Russian form
    out: list[str] = []
    for p in g2p_en.latin_word_phones(word):
        base, stressed = (p[:-1], True) if p.endswith(":") else (p, False)
        out.append(_LATIN_TO_RU.get((base, stressed), _LATIN_CONS.get(base, "")))
    s = "".join(out)
    return s if s else None


# vowels: the nearest Russian vowel; diphthongs keep both of their vowels
_LATIN_TO_RU = {
    ("145", True): "э+",  # cat
    ("a", True): "о+",  # cot
    ("^", True): "а+",  # cut
    ("U", True): "у+",  # book
    ("e", True): "ёр",  # bird, word, server: stressed like ё, and the r is heard in Russian
    ("E", True): "э+",  # bed
    ("i", True): "и+",  # seat
    ("I", True): "и+",  # sit
    ("u", True): "у+",  # computer
    ("A", True): "а+",  # water
    ("Y", True): "а+й",  # white
    ("J", True): "э+й",  # day
    ("O", True): "о+у",  # go
    ("y", True): "о+й",  # boy
    ("@", True): "а+у",  # now
    ("$", False): "а",
    ("@", False): "а",
    ("^", False): "а",
    ("a", False): "а",
    ("e", False): "ер",  # the -er of computer
    ("I", False): "и",
    ("i", False): "и",
    ("y", False): "и",
    ("u", False): "у",
    ("O", False): "оу",
    ("J", False): "ей",
}
# consonants; English th and w have no Russian counterpart
_LATIN_CONS = {
    "p": "п", "P": "п", "b": "б", "t": "т", "146": "т", "R": "т",  # R: the flapped t of water
    "d": "д", "164": "д", "k": "к", "K": "к", "g": "г", "f": "ф", "v": "в",
    "T": "с",  # thanks
    "D": "д",  # this
    "s": "с", "z": "з", "S": "ш", "Z": "ж", "C": "ч", "G": "дж", "h": "х", "r": "р",
    "l": "л", "L": "л", "w": "в", "j": "й", "m": "м", "n": "н", "N": "н",
    # "" (the glottal stop of "button") -> ""
}


_ONES = ("ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять",
         "десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать", "пятнадцать",
         "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать")
_TENS = ("", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто")
_HUNDREDS = ("", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот")
_SCALES = (
    ("миллион", "миллиона", "миллионов", 1_000_000),
    ("миллиард", "миллиарда", "миллиардов", 1_000_000_000),
    ("триллион", "триллиона", "триллионов", 1_000_000_000_000),
    ("квадриллион", "квадриллиона", "квадриллионов", 1_000_000_000_000_000),
    ("квинтиллион", "квинтиллиона", "квинтиллионов", 1_000_000_000_000_000_000),
)


def ru_number_to_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, r = _TENS[n // 10], n % 10
        return t if r == 0 else f"{t} {_ONES[r]}"
    if n < 1000:
        h, r = _HUNDREDS[n // 100], n % 100
        return h if r == 0 else f"{h} {ru_number_to_words(r)}"

    def plural(n: int, one: str, few: str, many: str) -> str:
        """Slavic plural form after a count ("миллион / миллиона / миллионов")."""
        if 11 <= n % 100 <= 14:
            return many
        if n % 10 == 1:
            return one
        if 2 <= n % 10 <= 4:
            return few
        return many

    def feminine(s: str) -> str:
        # тысяча is feminine: "двадцать одна тысяча", "сто две тысячи"
        for m, f in (("один", "одна"), ("два", "две")):
            if s == m or s.endswith(" " + m):
                return s[:len(s) - len(m)] + f
        return s

    if n < 1_000_000:
        th, r = n // 1000, n % 1000
        th_w = f"{feminine(ru_number_to_words(th))} {plural(th, 'тысяча', 'тысячи', 'тысяч')}"
        return th_w if r == 0 else f"{th_w} {ru_number_to_words(r)}"
    one, few, many, base = next((s for s in reversed(_SCALES) if n >= s[3]), _SCALES[0])
    hi, lo = n // base, n % base
    w = f"{ru_number_to_words(hi)} {plural(hi, one, few, many)}"
    return w if lo == 0 else f"{w} {ru_number_to_words(lo)}"


# ----------------------------------------------------------------------------
# G2P core (alphabet verified against the voice assets, see above)
# ----------------------------------------------------------------------------

def is_soft_sym(p: str) -> bool:
    return len(p) == 1 and p in SOFT_CONS


def is_voiced_obstruent(p: str) -> bool:
    return len(p) == 1 and p in VOICED_OBS


def is_voiceless_obstruent(p: str) -> bool:
    return len(p) == 1 and p in VOICELESS_OBS


def devoice(p: str) -> str:
    return {"b": "p", "B": "P", "g": "k", "G": "K", "d": "t", "D": "T",
            "v": "f", "V": "F", "z": "s", "w": "C", "Z": "S", "h": "x"}.get(p, "")


def voice(p: str) -> str:
    return {"p": "b", "P": "B", "k": "g", "K": "G", "t": "d", "T": "D",
            "f": "v", "F": "V", "s": "z", "C": "w", "S": "Z"}.get(p, "")


def is_ru_vowel(c: str) -> bool:
    return c in _RU_VOWELS


def is_iotated(c: str) -> bool:
    return c in _IOTATED


_CLITICS = frozenset(("в с к и а у о на по за до от из об под над про не ни но же бы ли то ко во со изо обо").split())


def is_ru_clitic(w: str) -> bool:
    """Monosyllabic function words that lose their stress to a neighbouring word."""
    return w in _CLITICS


def clean_word(raw: str) -> tuple[list[str], int | None]:
    """Strips explicit stress marks (`+` before a vowel, U+0301 / U+00B4 after it) and
    lowercases. Returns (letters, index of the explicitly stressed vowel if any)."""
    chars: list[str] = []
    stress: int | None = None
    nvow = 0
    pending = False
    for ch in raw:
        if ch in "+\u0301\u00B4`":
            # mark after a vowel -> that vowel; otherwise the next one
            if ch in "+`" and not (chars and is_ru_vowel(chars[-1])):
                pending = True
            elif stress is None:
                stress = max(nvow - 1, 0)
            continue
        lo = ch.lower()[0]
        if not _is_cyrillic(lo):
            continue
        if is_ru_vowel(lo):
            if pending and stress is None:
                stress = nvow
            pending = False
            nvow += 1
        chars.append(lo)
    if nvow == 0:
        stress = None
    return chars, stress


# Words whose Apple pronunciation was measured against Apple's own audio and is not
# what the letter-to-sound rules give.  The words in which е is said as э are not here:
# `assets/hard-e-ru.txt` has them, and the rules read them right.
RU_LEXICON: dict[str, str] = {w: p for w, p in (
    ("алексей", "@ L $ k C $ j"),
    ("аллея", "a L e @"),
    ("апреля", "^ p R e L ^"),
    ("аргументов", "^ r g J M e n t @ f"),
    ("аудиофайла", "^ J D $ o f @ j l @"),
    ("батарее", "b H t ^ R e I"),
    ("бегите", "b $ G i T I"),
    ("бежал", "b $ Z a l"),
    ("бежали", "B i Z a L $"),
    ("больнице", "B ^ L N i c ^"),
    ("большая", "b ^ L S a I"),
    ("большого", "b a L S o g @"),
    ("большое", "B ^ L S o I"),
    ("большой", "b A L S o j"),
    ("была", "b y l a"),
    ("важнее", "v ^ Z N e @"),
    ("важно", "V a Z n @"),
    ("верная", "V e r n @ ^"),
    ("верное", "V e r n @ @"),
    ("версия", "V e r C $ ^"),
    ("весёлые", "V $ C o l I @"),
    ("во", "v H"),
    ("война", "V ^ j n a"),
    ("воскресенья", "v @ s k R $ C e N j ^"),
    ("восьмая", "v ^ C m a ^"),
    ("вошёл", "v H S O l"),
    ("все", "F C e"),
    ("вы", "v I"),
    ("выйду", "V y j d J"),
    ("выпей", "v y P I j"),
    ("герцах", "G e r c I x"),
    ("гигабайт", "G i g ^ b a j t"),
    ("главные", "G l A v n I I"),
    ("голосовой", "G O L I s ^ v o j"),
    ("горячо", "g @ R I Q O"),
    ("грамматика", "g r ^ m m a T $ k @"),
    ("грустная", "g r u C n @ @"),
    ("грязное", "G R A z n @ ^"),
    ("даже", "d A Z I"),
    ("дальняя", "d a L n I @"),
    ("дам", "d A m"),
    ("двадцать", "D v a c I T"),
    ("девяносто", "D $ V $ n o s t @"),
    ("девятнадцать", "D I V $ t n a c @ T"),
    ("девятьсот", "D I V @ T s o t"),
    ("декабрь", "D E k A b R"),
    ("делали", "D i l @ L $"),
    ("деревьев", "D i R e V j $ f"),
    ("деревья", "D i R e V j ^"),
    ("десятая", "D $ C A t @ ^"),
    ("десять", "D e C $ T"),
    ("длинная", "d L i n n @ ^"),
    ("длинные", "d L i N n @ I"),
    ("дни", "d N i"),
    ("добрый", "d H b r I j"),
    ("дождя", "D ^ Z D A"),
    ("доллара", "d O l a r @"),
    ("дому", "d O m J"),
    ("дороге", "d A r a G $"),
    ("дорого", "d o r I v @"),
    ("дочери", "D o Q $ R $"),
    ("другое", "d r Y g o @"),
    ("думать", "d U m @ T"),
    ("если", "j e C L $"),
    ("жюри", "Z J R i"),
    ("забудь", "z A b u T"),
    ("забыл", "z ^ b O l"),
    ("забыли", "z o b ^ L $"),
    ("закрытая", "z ^ k r y t @ ^"),
    ("занят", "z a N $ t"),
    ("занята", "z @ N $ t a"),
    ("заняты", "z a N $ t I"),
    ("злая", "w l A ^"),
    ("играй", "@ g r a j"),
    ("идти", "$ T T i"),
    ("им", "$ m"),
    ("иметь", "$ M e T"),
    ("история", "I s t H R $ ^"),
    ("их", "$ x"),
    ("июля", "I j U L ^"),
    ("июня", "I j U N ^"),
    ("каждая", "k A Z d @ @"),
    ("каждое", "k A Z d ^ I"),
    ("казался", "k ^ z a l C ^"),
    ("какая", "k a k A @"),
    ("какое", "K ^ k O A"),
    ("каньон", "K a N j o n"),
    ("капля", "k a p L ^"),
    ("ко", "k H"),
    ("командная", "k O m A n d n @ H"),
    ("который", "k @ t O r I j"),
    ("лишь", "L $ S"),
    ("любил", "L U B i l"),
    ("любить", "L U B i T"),
    ("магазина", "M H g ^ w i n o"),
    ("маленькие", "m a L e N K i I"),
    ("маленький", "m a L ^ N K $ j"),
    ("мая", "m a ^"),
    ("месяц", "M e C $ c"),
    ("месяце", "M i s $ c I"),
    ("месяцев", "M e C $ c I f"),
    ("миллисекунду", "M y L L E C e k J n d J"),
    ("моего", "m O j v o"),
    ("мой", "m H j"),
    ("москва", "m H s k v a"),
    ("мы", "m I"),
    ("наушников", "N ^ u S N $ k @ f"),
    ("наша", "n a S I"),
    ("низкое", "N y s k @ I"),
    ("новое", "n o V ^ I"),
    ("ноября", "N o j b R a"),
    ("нужное", "n u Z n @ @"),
    ("нужные", "n u Z n @ @"),
    ("объявление", "a b j $ v L e N j $"),
    ("окне", "@ k N e"),
    ("октября", "@ k T I b R A"),
    ("операционная", "^ P $ r @ c I o n n @ ^"),
    ("остался", "O C t a l C I"),
    ("остаюсь", "^ s t ^ j U C"),
    ("открытая", "^ t k r y t @ ^"),
    ("павильон", "p @ V $ L j O n"),
    ("памяти", "p a M $ T $"),
    ("пенсия", "P i N C I @"),
    ("первая", "P e r v @ ^"),
    ("первое", "P e r v @ ^"),
    ("песня", "P e C N ^"),
    ("плохое", "p l ^ x o ^"),
    ("пожалуйста", "p ^ Z a l s t @"),
    ("позднее", "p @ w n i I"),
    ("поздняя", "p o w N $ ^"),
    ("позже", "p o w Z I"),
    ("пользуюсь", "p O L z J j C"),
    ("помочь", "p ^ m O Q"),
    ("понял", "p o N $ l"),
    ("поняла", "p @ N $ l a"),
    ("поняли", "p O N I L $"),
    ("последнее", "p A s L e D N I ^"),
    ("последние", "P a C L e d N @ I"),
    ("последний", "p ^ C L e d N $ j"),
    ("последним", "P a s L e D N $ m"),
    ("последняя", "P a C L e d N I ^"),
    ("правильные", "p R a V $ L n I ^"),
    ("преобразование", "P R i I b R @ z ^ v a N j $"),
    ("преобразования", "P R y ^ b r @ z ^ v a N I I"),
    ("при", "P r $"),
    ("приветствуем", "p R $ V e c t v Y j m"),
    ("придёте", "P R e D O T $"),
    ("приятная", "p R $ j A t n @ ^"),
    ("продала", "p r @ d @ l a"),
    ("простая", "p r ^ s t a ^"),
    ("простое", "P r ^ s t o @"),
    ("пятнадцать", "P $ t n a c @ T"),
    ("пятница", "P A t N $ c @"),
    ("пятницы", "P A t N $ c I"),
    ("пятьдесят", "P I D $ C A t"),
    ("пятьсот", "P @ c o t"),
    ("радио", "r a D $ H"),
    ("раннее", "r a n N $ I"),
    ("ранняя", "r a N N @ ^"),
    ("ребёнку", "R y B O n k J"),
    ("решения", "R E S E N $ @"),
    ("себе", "C i B e"),
    ("седьмые", "C I D m y ^"),
    ("семьдесят", "C e M D $ C $ t"),
    ("сентября", "C $ N T $ b R A"),
    ("серверу", "s E r V $ r J"),
    ("сердце", "C e r c I"),
    ("сильнее", "C $ L N i I"),
    ("синтез", "C i n t I s"),
    ("синтеза", "C i n t I z @"),
    ("скоростях", "C k o r I C T $ x"),
    ("слабая", "s l a b @ ^"),
    ("слабое", "s L a b @ I"),
    ("следуй", "C L e d J j"),
    ("сложнее", "C l @ Z N E I"),
    ("слушать", "s l u S I T"),
    ("спокойная", "C P ^ k o j n @ A"),
    ("спокойные", "C P ^ k o j n I I"),
    ("среде", "s R I D e"),
    ("станция", "s t a n c I ^"),
    ("старая", "s t a r @ ^"),
    ("старое", "C t a r @ I"),
    ("стулья", "C t U L j @"),
    ("твой", "t v H j"),
    ("тесте", "t E s T $"),
    ("тихое", "T y x I I"),
    ("токио", "t o K $ o"),  # То́кио with a full last о, as it is meant; Apple's voice reduces it
    ("толстая", "t o l s t @ ^"),
    ("тонкая", "t o n k @ ^"),
    ("третья", "t R e T j ^"),
    ("ты", "t I"),
    ("тысяч", "t y C $ Q"),
    ("тысяча", "t I C $ Q ^"),
    ("тысячам", "t y C $ Q H m"),
    ("тысячи", "t y C $ Q $"),
    ("тысячу", "t y C $ Q Y"),
    ("тяжело", "t i Z I l O"),
    ("убери", "J B $ R $"),
    ("убирал", "u B $ r a l"),
    ("удалю", "J d H L U"),
    ("удобная", "U d o b n @ ^"),
    ("удобное", "U d O b n H I"),
    ("узкая", "u s k @ ^"),
    ("узкие", "U s K I I"),
    ("узкое", "u s k A ^"),
    ("умные", "u m n I @"),
    ("цифр", "c y f r"),
    ("цифра", "c y f r @"),
    ("цифрами", "c y f r @ M $"),
    ("цифры", "c y f r I"),
    ("частот", "Q I s t o t"),
    ("частоты", "Q I s t o t I"),
    ("часы", "Q @ s y"),
    ("четвёртая", "Q I t V O r t @ ^"),
    ("шампиньон", "S I m P $ N j O n"),
    ("шестьсот", "S I s o t"),
    ("шоссе", "S ^ s s E"),
    ("юноша", "j U N I S @"),
    ("яблоко", "j O b l @ k @"),
    ("языках", "j I z I k A x"),
    ("языке", "j I z I K e"),
)}

# Words whose pronunciation cannot be derived by rule (Siri symbols).
_IRREGULAR: dict[str, str] = {
    "что": "S t o",
    "чтобы": "S t o b I",
    "чтоб": "S t o p",
    "конечно": "k ^ N e S n @",
    "скучно": "C k U S n @",
    "нарочно": "n @ r o S n @",
    "сегодня": "C $ v o d N ^",
    "сейчас": "C $ Q A s",  # the й is not pronounced
    "здравствуйте": "z d r A s t v J j T I",
    "здравствуй": "z d r A s t v J j",
    # the уй is not pronounced, and the л stays hard: measured against Apple's own audio
    # (the soft L was 7 units farther), the same as RU_LEXICON has it
    "пожалуйста": "p ^ Z a l s t @",
    "английский": "^ n g L i s K $ j",  # no й before с
    "английские": "^ n g L i j s K i j",
    "английское": "^ n g L i j s k o j",
    # long consonants that the spelling does not show consistently
    "программа": "p r ^ g r a m m @",
    "программе": "p r ^ g r a M M $",
    "программу": "p r ^ g r a m m J",
    "программы": "p r ^ g r a m m I",
    "грамматика": "g r @ m m a T $ k @",
    "долларе": "d o l l @ R $",
    "доллары": "d o l l @ r I",
    "иллюстрация": "$ L L Y s t r a c I j",
    "коллеги": "k ^ L L e G $",
    "миллисекунду": "M $ L L $ s $ k u n d J",
    # numbers and other words with a consonant dropped or merged
    "одиннадцать": "^ D i n ^ c a T",
    "шестьдесят": "S E C D D $ C A t",
    "приветствую": "p R $ V e c t v J Y",
    "приветствуем": "p R $ V e c t v J j m",
    "съешь": "s j e S",
    "вверх": "f V e r x",
    "моего": "m @ j v o",
    # forms of русский / Россия and of Apple as Apple's lexicon has them
    "русский": "r u s K $ j",
    "русские": "r u s s K j",
    "русская": "r u s K @ j @",
    "русском": "r u s s K @ m",
    "россия": "r ^ s i j",
    "россии": "r ^ s i $",
    "эппл": "E p p l",
    "эппла": "E p p l @",
    "эпплу": "E p p l J",
    "солнце": "s o n c y",
    "сердце": "C e r c y",
    "чувство": "Q U s t v @",
    "бог": "b o x",
    "счёт": "W O t",
    "яхта": "j a x t @",
}


def ru_irregular(word: str) -> list[str] | None:
    sp = _IRREGULAR.get(word)
    return None if sp is None else sp.split()


def _replace_all(chars: list[str], frm: tuple[str, ...], to: tuple[str, ...]) -> None:
    i = 0
    while i + len(frm) <= len(chars):
        if tuple(chars[i:i + len(frm)]) == frm:
            chars[i:i + len(frm)] = list(to)
        i += 1


def apply_ru_ortho(chars: list[str], stress_vi: int | None) -> None:
    """Orthographic simplifications applied before letter-to-sound conversion.  Only the -ние
    rule removes a vowel, and it never touches a word whose last two vowels carry the stress."""
    n = len(chars)
    # plural verb ending -ете after a vowel keeps its middle vowel and drops the final one
    # (делаете -> "D e l @ j $ T"), unlike -ет (делает -> "D e l @ j t")
    if n >= 5:
        nv = sum(1 for c in chars if is_ru_vowel(c))
        if chars[n - 3:n] == ["е", "т", "е"] and is_ru_vowel(chars[n - 4]) and stress_vi != nv - 1:
            chars[n - 3:n] = ["ь", "е", "т", "ь"]  # "ете" -> "ьеть"
    # verbal nouns in -ние: the и is not pronounced (чтение -> "Q T e N j @", объявление)
    if n >= 4:
        nv = sum(1 for c in chars if is_ru_vowel(c))
        last_two_unstressed = stress_vi is None or stress_vi + 2 < nv
        if chars[n - 3:n] == ["н", "и", "е"] and is_ru_vowel(chars[n - 4]) and last_two_unstressed:
            chars[n - 2] = "ь"  # "ние" -> "нье"
    # unstressed -ого / -его (genitive / adjective endings) is pronounced -ово / -ево
    if n >= 4:
        tail = chars[n - 3:]
        stem = "".join(chars[:n - 3])
        # много and its compounds keep [g]
        if (tail == ["о", "г", "о"] or tail == ["е", "г", "о"]) and not stem.endswith("мн"):
            chars[n - 2] = "в"
    # -ться / -тся -> -ца
    k = len(chars)
    if k >= 4:
        if chars[k - 4:k] == ["т", "ь", "с", "я"]:
            chars[k - 4:k] = ["ц", "а"]
        elif chars[k - 3:k] == ["т", "с", "я"]:
            chars[k - 3:k] = ["ц", "а"]
    # silent-consonant clusters
    _replace_all(chars, ("с", "т", "н"), ("с", "н"))
    _replace_all(chars, ("з", "д", "н"), ("з", "н"))
    _replace_all(chars, ("с", "т", "л"), ("с", "л"))
    _replace_all(chars, ("в", "с", "т", "в"), ("с", "т", "в"))
    _replace_all(chars, ("н", "т", "с", "т", "в"), ("н", "с", "т", "в"))  # агентство
    _replace_all(chars, ("з", "с", "к"), ("с", "к"))  # французский, узбекский
    _replace_all(chars, ("л", "н", "ц"), ("н", "ц"))
    _replace_all(chars, ("р", "д", "ц"), ("р", "ц"))
    _replace_all(chars, ("н", "д", "с", "к"), ("н", "с", "к"))
    _replace_all(chars, ("н", "т", "с", "к"), ("н", "с", "к"))
    # assimilated affricates / fricatives
    _replace_all(chars, ("с", "ч"), ("щ",))
    _replace_all(chars, ("з", "ч"), ("щ",))
    _replace_all(chars, ("т", "ч"), ("ч",))
    _replace_all(chars, ("д", "ч"), ("ч",))
    _replace_all(chars, ("т", "ц"), ("ц",))
    _replace_all(chars, ("д", "ц"), ("ц",))


def ru_stress_index(chars: list[str], explicit: int | None, word: str) -> int | None:
    """Index (0-based, among vowels) of the stressed vowel: explicit marks, ё, clitic
    detection, then `stress-ru-overrides.txt` and `stress-ru.txt`; suffix rules only for
    a word neither has.  `None` for an unstressed clitic."""
    nv = sum(1 for c in chars if is_ru_vowel(c))
    if nv == 0:
        return None
    if explicit is not None:
        return min(explicit, nv - 1)
    # The overrides are the user's word, and come before ё: ё carries the stress in all but
    # a few words (трёхэта́жный), and that is where those are put
    found = stress_dict.lookup_override(word)
    if found is not None:
        return min(found[0], nv - 1)
    yo = next((k for k, c in enumerate(chars) if c == "ё"), None)
    if yo is not None:
        # the position among the vowels, as the Rust engine counts it
        return sum(1 for c in chars[:yo] if is_ru_vowel(c))
    if nv == 1 and is_ru_clitic(word):
        return None  # unstressed clitic: reduce relative to the following word
    if nv == 1:
        return 0
    # The overrides of the generated dictionary decide first, then the dictionary.  It
    # holds one reading for a word whose stress depends on context, and that reading is
    # used unless the overrides give another.
    found = stress_dict.lookup(word)
    if found is not None:
        return min(found[0], nv - 1)
    # a word written with э for its е (модэль, as the voice says it) has the stress of
    # its spelling
    if "э" in word:
        found = stress_dict.lookup(word.replace("э", "е"))
        if found is not None:
            return min(found[0], nv - 1)
    return guess_ru_stress(word, nv)


@dataclass
class VowelCtx:
    """Context of one vowel letter inside a word."""
    prev_cons: str | None  # last consonant symbol emitted before this vowel
    glide: bool  # word-initial, or after a vowel / ь / ъ: needs a /j/ onset
    word_initial: bool
    after_vowel: bool  # the previous letter is a vowel
    after_yerik: bool  # the previous letter is ь / ъ
    stressed: bool
    pretonic: bool  # the stressed vowel comes directly after this one
    final_vowel: bool


def ru_vowel_syms(c: str, ctx: VowelCtx) -> list[str]:
    """Picks the Siri phoneme symbol(s) for a Russian vowel letter (see the alphabet table
    at the top of this module).  The rules were derived by matching Apple's own audio.

    Stressed vowels keep their full quality; a soft consonant in front selects the
    palatal-coloured variant (а -> A, у -> U).  Unstressed vowels are reduced:
      о/а  -> "^" right before the stress, "@" elsewhere
      е/и  -> "$" after a soft consonant; "I" after ж / ш / ц, or word-initially right
              before the stress (извините, имя)
      я    -> "y" after a soft consonant, "$" after a hard one, "I" word-finally
      ы    -> "I"
      у/ю  -> "J" after a hard consonant, "Y" after a soft one
    """
    soft = ctx.prev_cons is not None and is_soft_sym(ctx.prev_cons)
    after_zhs = ctx.prev_cons in ("Z", "S")  # always-hard ж / ш
    after_ts = ctx.prev_cons == "c"  # always-hard ц
    reduced_a = "^" if ctx.pretonic else "@"
    out: list[str] = []
    if c == "о" and ctx.after_yerik:
        # о after ь / л keeps its /j/ onset (батальон -> "L j o n", каньон -> "N j o n")
        out.append("j")
        sym = "o" if ctx.stressed else "@"
    elif c in "ао" and ctx.stressed:
        # а / о: full when stressed; directly before the stress "^", elsewhere "@"
        sym = "A" if (c == "а" and soft) else ("a" if c == "а" else "o")
    elif c in "ао":
        sym = reduced_a
    elif c == "я" and ctx.glide:
        out.append("j")
        sym = "A" if ctx.stressed else ("$" if ctx.pretonic else "@")
    elif c == "я":
        if ctx.stressed:
            sym = "A"
        elif ctx.final_vowel:
            # неделя -> "L I", but время / имя end in "M @"
            sym = "@" if ctx.prev_cons == "M" else "I"
        elif soft:
            sym = "y"  # рябина -> "R y B i n @"
        else:
            sym = "$"  # месяц -> "M e C $ c"
    elif c == "ё":
        if ctx.glide:
            out.append("j")
        sym = "O"
    elif c == "э":
        sym = "E" if ctx.stressed else "I"
    elif c in "еи" and (after_zhs or after_ts):
        # after the always-hard ж / ш / ц: е -> E / I, и -> y (ж, ш) or i (ц) / I
        if c == "е" and ctx.stressed:
            sym = "E"
        elif c == "и" and ctx.stressed and after_zhs:
            sym = "y"  # шина -> "S y n @"
        elif c == "и" and ctx.stressed:
            sym = "i"  # цирк -> "c i r k"
        else:
            sym = "I"  # должен -> "d o l Z I n", станция -> "s t a N c I j"
    elif c == "е":
        if ctx.glide:
            out.append("j")
            sym = "e" if ctx.stressed else "$"
        else:
            sym = "e" if ctx.stressed else "$"
    elif c == "и":
        if ctx.after_yerik:
            out.append("j")  # семьи -> "C e M j i", третьи -> "t R e T j $"
        if ctx.stressed:
            sym = "i"
        elif ctx.word_initial and ctx.pretonic:
            sym = "I"  # имя -> "I M @", извините -> "I z V $ N i T $"
        else:
            sym = "$"
    elif c == "ы":
        sym = "y" if ctx.stressed else "I"
    elif c == "у":
        # after a soft consonant (люди, ключ) "U", after a hard one (утро, русский, могу) "u"
        if ctx.stressed:
            sym = "U" if soft else "u"
        else:
            sym = "Y" if soft else "J"
    elif c == "ю":
        # word-final unstressed ю after a vowel carries no /j/ (чаю -> Q A Y), but keeps it
        # after ь (дверью -> "d V e R j Y")
        if ctx.glide and not (ctx.final_vowel and not ctx.stressed and ctx.after_vowel):
            out.append("j")
        sym = "U" if ctx.stressed else "Y"
    else:
        sym = "@"
    out.append(sym)
    return out


def cons_is_soft(chars: list[str], i: int) -> bool:
    """Whether the consonant letter at `i` is pronounced palatalized: before ь or a soft
    vowel always; т/д/с/з/н additionally take the softness of a following soft dental
    consonant or ч/щ (идти, жизнь, женщина, пончик)."""
    c = chars[i]
    if c in "чщй":
        return True
    if c in "жшц":
        return False
    j = i + 1
    while j < len(chars) and chars[j] == c:
        j += 1  # doubled consonant letter: look past the twin
    if j >= len(chars):
        return False
    nxt = chars[j]
    if nxt == "ь":
        return True
    if is_iotated(nxt) or nxt == "и":
        return True
    if is_ru_vowel(nxt):
        return False
    # assimilative softness: т / д / с / з / н soften before a soft dental or before ч / щ
    # (идти, жизнь, женщина, пончик), but not before soft labials or velars (ответ, тонкий)
    return c in "тдсзн" and nxt in "тдсзнчщ" and cons_is_soft(chars, j)


_HARD_SYM = dict(zip("пбтдкгфвсзхмнлржшцчщй", "p b t d k g f v s z x m n l r Z S c Q W j".split()))
_SOFT_SYM = dict(zip("пбтдкгфвсзхмнлр", "P B T D K G F V C w X M N L R".split()))


def hard_sym(c: str) -> str:
    return _HARD_SYM.get(c, "")


def soft_sym(c: str) -> str:
    return _SOFT_SYM.get(c, "")


def word_to_ru_phones(raw: str, next_stressed_first: bool | None) -> list[str]:
    """Converts one Russian word into Siri ru-RU phoneme symbols.
    `next_stressed_first` tells whether the following word carries its stress on the
    first syllable; it drives vowel reduction of unstressed clitics (на, не, и ...)."""
    chars, explicit = clean_word(raw)
    if not chars:
        return []
    word = "".join(chars)
    # The е an LLM wrote where the voice says ё (надежный -> надёжный, все stays все):
    # `assets/e-to-yo-ru-overrides.txt` keeps its exceptions and the stress dictionary
    # tells the rest.  Before the irregulars and the measured table: they are keyed by the
    # corrected spelling (счёт, вошёл).  The е and the ё sit in the same vowel slot, so
    # `chars` is rebuilt from the corrected word and the stress index is unchanged.
    word = e_to_yo.fix(word)
    chars = list(word)
    sp = ru_irregular(word)
    if sp is not None:
        return sp
    # The е the voice says as э (`assets/hard-e-ru.txt`), before the rules and before the
    # measured table: that table was filled without the list.
    hard = hard_e.positions(word)
    # a measured pronunciation wins over the rules, unless the caller marked the stress
    if explicit is None and not hard:
        sp = RU_LEXICON.get(word)
        if sp is not None:
            return sp.split()
    stress_vi = ru_stress_index(chars, explicit, word)

    # Every such е becomes э, and the rules do the rest: the consonant before it is not
    # softened (модэль -> "m ^ d E L", сэксуально -> "s I k s J a L n @")
    for i in hard:
        if i < len(chars):
            chars[i] = "э"
    apply_ru_ortho(chars, stress_vi)
    if not chars:
        return []

    phones: list[str] = []
    seen_vowels = 0
    prev_cons: str | None = None
    n = len(chars)
    n_vowels = sum(1 for c in chars if is_ru_vowel(c))
    i = 0
    while i < n:
        c = chars[i]
        if c in "ьъ":
            i += 1
            continue
        if is_ru_vowel(c):
            final_vowel = i + 1 == n
            after_vowel = i > 0 and is_ru_vowel(chars[i - 1])
            after_j = i > 0 and chars[i - 1] == "й"
            after_yerik = i > 0 and chars[i - 1] in "ьъ"
            if stress_vi is not None:
                stressed = seen_vowels == stress_vi
            else:
                stressed = next_stressed_first is None
            # An unstressed е / я / ю right behind another vowel keeps only its /j/ when more
            # letters follow (делает -> "j t", моего -> "j v o", знают -> "j t").  Word-finally
            # there is no /j/ at all: е / я become a plain reduced "I" (большое -> "o I",
            # новая -> "@ I") and ю becomes "Y" (чаю -> "Q A Y").
            final_reduced = not stressed and final_vowel and c in "ея" and (after_vowel or after_j)
            elided = not stressed and not final_vowel and after_vowel and c in "еяю"
            glide = i == 0 or after_vowel or after_yerik
            # the preposition о is "^" wherever the stress of the next word falls
            # (о погоде, о заре), as Apple's voice says it
            if word == "о":
                pretonic = True
            elif stress_vi is not None:
                pretonic = seen_vowels + 1 == stress_vi
            else:
                pretonic = next_stressed_first is True
            ctx = VowelCtx(prev_cons, glide, i == 0, after_vowel, after_yerik, stressed, pretonic, final_vowel)
            seen_vowels += 1
            if final_reduced:
                phones.append("I")
                prev_cons = None
                i += 1
                continue
            if elided:
                phones.append("j")
                prev_cons = None
                i += 1
                continue
            phones.extend(ru_vowel_syms(c, ctx))
            prev_cons = None
            i += 1
            continue
        # consonant
        # the й of -ое / -ые / -ие is silent before a word-final unstressed е
        if c == "й" and i + 1 < n and chars[i + 1] == "е" and i + 2 == n and stress_vi != n_vowels - 1:
            i += 1
            continue
        # doubled consonant letters: a long с/з/ш/ж/н/р keeps two phones (класс, терраса,
        # ванна, жужжит); the others collapse to one (пицца, аллея, грамматика)
        if i + 1 < n and chars[i + 1] == c and not (c in "жшзснр" and not (c == "с" and i + 2 < n and chars[i + 2] == "к")):
            # ... but сс before к stays single (русский, французский)
            i += 1  # collapse doubled consonant letters
            continue
        if c in "чщй":
            sym = hard_sym(c)
        elif cons_is_soft(chars, i):
            sym = soft_sym(c)
        else:
            sym = hard_sym(c)
        if sym:
            phones.append(sym)
            prev_cons = sym
        i += 1

    # г -> х before к / ч (мягкий, легко, легче)
    for idx in range(len(phones)):
        if phones[idx] in ("g", "G") and idx + 1 < len(phones) and phones[idx + 1] in ("k", "K", "Q", "W"):
            phones[idx] = "x"
    # regressive voicing assimilation between adjacent obstruents
    m = len(phones)
    for idx in range(max(m - 1, 0) - 1, -1, -1):
        cur, right = phones[idx], phones[idx + 1]
        if is_voiced_obstruent(cur) and is_voiceless_obstruent(right):
            phones[idx] = devoice(cur)
        elif is_voiceless_obstruent(cur) and is_voiced_obstruent(right) and right not in ("v", "V", "h"):
            v = voice(cur)
            if v:
                phones[idx] = v
    # word-final devoicing of obstruents (and any voiced cluster before them)
    for idx in range(m - 1, -1, -1):
        cur = phones[idx]
        if is_voiced_obstruent(cur):
            phones[idx] = devoice(cur)
        elif not is_voiceless_obstruent(cur):
            break
    return phones


def guess_ru_stress(word: str, num_v: int) -> int:
    # Common suffixes with predictable Russian stress
    if word.endswith("ировать") or word.endswith("изировать"):
        return max(num_v - 4, 0)
    if word.endswith("овать") or word.endswith("евать") or word.endswith("ировать"):
        return max(num_v - 3, 0)
    if (word.endswith("ение") or word.endswith("ание") or word.endswith("яние") or word.endswith("анный")
            or word.endswith("янный") or word.endswith("енный") or word.endswith("ующей") or word.endswith("ующий")):
        return max(num_v - 3, 0)
    if (word.endswith("ция") or word.endswith("ние") or word.endswith("тие") or word.endswith("ость")
            or word.endswith("ский") or word.endswith("ская") or word.endswith("ское") or word.endswith("ские")
            or word.endswith("ить") or word.endswith("ать") or word.endswith("ять") or word.endswith("еть")
            or word.endswith("ый") or word.endswith("ий") or word.endswith("ая") or word.endswith("ое")):
        return max(num_v - 2, 0)
    return max(num_v - 2, 0)
