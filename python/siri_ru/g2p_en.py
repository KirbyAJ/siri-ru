"""English words inside Russian text: the phonemes of one English word, in Apple's Nashville
Alphabet (verified against SiriTTS.framework/Resources/PhoneticAlphabet/en-US_nashville).

A word in Latin letters inside Russian text is said in English with a Russian accent:
`g2p_ru` asks this front-end for the word's phonemes and writes them in Russian letters.
Only single words are pronounced here; Russian text is never chunked or normalized by
English rules.
"""

from __future__ import annotations

_VOWELS = ("145", "a", "A", "E", "I", "i", "J", "O", "U", "u", "^", "$", "Y", "@", "y", "e")
_LETTERS = {
    "A": "J:", "B": "b i:", "C": "s i:", "D": "d i:", "E": "i:", "F": "E: f", "G": "G i:", "H": "J: C",
    "I": "Y:", "J": "G J:", "K": "K J:", "L": "E: l", "M": "E: m", "N": "E: n", "O": "O:", "P": "P i:",
    "Q": "K j u:", "R": "a: r", "S": "E: s", "T": "146 i:", "U": "j u:", "V": "v i:", "W": "d ^: b L j u",
    "X": "E: k s", "Y": "w Y:", "Z": "z i:",
}


def latin_word_phones(word: str) -> list[str]:
    """Phonemes of one English word, for voices of other languages saying it."""
    all_caps = 2 <= len(word) <= 5 and all(c.isascii() and c.isupper() for c in word)
    # Inside another language, a short word in capitals is an acronym and its letters are
    # named (USB, HDMI, LED), the few that are words even there excepted.  Capitals with
    # five letters are more often an ordinary word written in capitals (HELLO, WORLD), when
    # English running text knows it.
    lex = LEXICON
    spelled = (all_caps and word not in ("NASA", "NATO", "UNESCO", "WIFI")
               and not (len(word) == 5 and word.lower() in lex))
    if spelled:
        return spelled_letters(word)
    return word_to_nashville(word, lex)


def word_to_nashville(raw: str, lex: dict[str, str]) -> list[str]:
    """Converts one English word into Apple Nashville phonemes."""
    lower = raw.lower()

    # Direct lexicon lookup
    ph = lex.get(lower)
    if ph is not None:
        return apply_nashville_allophones(ph.split())

    # All-caps short acronyms (e.g. "API", "TTS", "CPU", "WAV", "SQL") -> spell letters
    if 2 <= len(raw) <= 5 and all(c.isascii() and c.isupper() for c in raw):
        # Unless it's a pronounceable acronym like NASA/WAVE/RUST
        has_vowel = any(c in "AEIOU" for c in raw)
        if not has_vowel or raw in ("API", "CLI", "GUI", "URL", "URI", "IOS", "SDK", "MIL", "RNN", "GRU", "PCM", "WAV", "AI"):
            return spelled_letters(raw)

    # Morphological inflection fallback (possessive 's, plurals -s/-es, past -ed, -ing, -ly)
    if lower.endswith("'s"):
        ph = lex.get(lower[:-2])
        if ph is not None:
            v = ph.split()
            append_s_suffix(v)
            return apply_nashville_allophones(v)
    if len(lower) > 4:
        if lower.endswith("ing"):
            ph = lex.get(lower[:-3]) or lex.get(lower[:-3] + "e")
            if ph is not None:
                return apply_nashville_allophones(ph.split() + ["I", "N"])
        if lower.endswith("ed"):
            ph = lex.get(lower[:-2]) or lex.get(lower[:-2] + "e")
            if ph is not None:
                v = ph.split()
                append_ed_suffix(v)
                return apply_nashville_allophones(v)
        if lower.endswith("ly"):
            ph = lex.get(lower[:-2])
            if ph is not None:
                return apply_nashville_allophones(ph.split() + ["l", "i"])
        if lower.endswith("es"):
            ph = lex.get(lower[:-2])
            if ph is not None:
                v = ph.split()
                append_s_suffix(v)
                return apply_nashville_allophones(v)
        if lower.endswith("s"):
            ph = lex.get(lower[:-1])
            if ph is not None:
                v = ph.split()
                append_s_suffix(v)
                return apply_nashville_allophones(v)

    # Rule-based English Letter-to-Sound (LTS) engine
    return apply_nashville_allophones(english_lts(lower))


def spelled_letters(raw: str) -> list[str]:
    """An acronym read letter by letter: "USB" -> the names of U, S and B."""
    out: list[str] = []
    for ch in raw:
        out.extend(_LETTERS.get(ch, "").split())
    return out


def append_s_suffix(v: list[str]) -> None:
    last = v[-1] if v else None
    if last in ("s", "z", "S", "Z", "C", "G"):
        v.extend(["I", "z"])
    elif last in ("p", "P", "t", "146", "k", "K", "f", "T"):
        v.append("s")
    else:
        v.append("z")


def append_ed_suffix(v: list[str]) -> None:
    last = v[-1] if v else None
    if last in ("t", "146", "d"):
        v.extend(["I", "d"])
    elif last in ("p", "P", "k", "K", "f", "s", "S", "C", "T"):
        v.append("t")
    else:
        v.append("d")


def is_vowel_sym(s: str) -> bool:
    return s.rstrip(":") in _VOWELS


def is_stressed_vowel(s: str) -> bool:
    return s.endswith(":") and is_vowel_sym(s)


def apply_nashville_allophones(phones: list[str]) -> list[str]:
    """Applies Apple's `g2p_lhp_rule.dat` allophone post-processing:
      - Aspirates word-initial / stressed-onset stops: p->P, t->146, k->K (not after s)
      - Ensures at least one primary-stressed vowel in content words
    """
    if not phones:
        return phones
    n = len(phones)
    for i in range(n):
        after_s = i > 0 and phones[i - 1] == "s"
        nxt = phones[i + 1] if i + 1 < n else None
        next_is_sonorant = nxt is not None and (is_vowel_sym(nxt) or nxt in ("r", "l", "w", "j"))
        stressed_ahead = (i + 1 < n and is_stressed_vowel(phones[i + 1])) or (
            i + 2 < n and phones[i + 1] in ("r", "l", "w", "j") and is_stressed_vowel(phones[i + 2]))
        if not after_s and (i == 0 or stressed_ahead) and next_is_sonorant:
            if phones[i] == "p":
                phones[i] = "P"
            elif phones[i] == "t":
                phones[i] = "146"
            elif phones[i] == "k":
                phones[i] = "K"
    return phones


def english_lts(word: str) -> list[str]:
    """Rule-based English Letter-to-Sound engine producing Apple Nashville phonemes."""
    chars = [c for c in word if c.isascii() and c.isalpha()]
    n = len(chars)
    if n == 0:
        return []
    out: list[str] = []

    def is_v(c: str) -> bool:
        return c in "aeiouy"

    def slice_eq(idx: int, pat: str) -> bool:
        return idx + len(pat) <= n and "".join(chars[idx:idx + len(pat)]) == pat

    i = 0
    while i < n:
        # Common suffixes at end of word
        if i + 4 == n and slice_eq(i, "tion"):
            out.extend(["S", "$", "n"])
            i += 4
            continue
        if i + 4 == n and slice_eq(i, "sion"):
            prev_v = i > 0 and is_v(chars[i - 1])
            out.extend(["Z" if prev_v else "S", "$", "n"])
            i += 4
            continue
        if i + 4 == n and slice_eq(i, "ture"):
            out.extend(["C", "e"])
            i += 4
            continue
        if i + 4 == n and (slice_eq(i, "able") or slice_eq(i, "ible")):
            out.extend(["$", "b", "L"])
            i += 4
            continue
        if i + 4 == n and slice_eq(i, "ment"):
            out.extend(["m", "$", "n", "t"])
            i += 4
            continue
        if i + 4 == n and slice_eq(i, "ness"):
            out.extend(["n", "$", "s"])
            i += 4
            continue
        if i + 3 == n and slice_eq(i, "ing") and i >= 2:
            out.extend(["I", "N"])
            i += 3
            continue
        if i + 3 == n and slice_eq(i, "ous"):
            out.extend(["$", "s"])
            i += 3
            continue
        if i + 3 == n and slice_eq(i, "ful"):
            out.extend(["f", "U", "l"])
            i += 3
            continue
        if i + 3 == n and slice_eq(i, "igh"):
            out.append("Y")
            i += 3
            continue
        if slice_eq(i, "igh"):
            out.append("Y")
            i += 3
            continue
        if slice_eq(i, "ough"):
            out.append("O")
            i += 4
            continue
        if slice_eq(i, "tch"):
            out.append("C")
            i += 3
            continue
        if slice_eq(i, "dge"):
            out.append("G")
            i += 3
            continue
        if slice_eq(i, "sch"):
            out.extend(["s", "k"])
            i += 3
            continue
        if slice_eq(i, "chr"):
            out.extend(["k", "r"])
            i += 3
            continue
        # Consonant digraphs
        if slice_eq(i, "ch"):
            out.append("C")
            i += 2
            continue
        if slice_eq(i, "sh"):
            out.append("S")
            i += 2
            continue
        if slice_eq(i, "th"):
            # Voiced DH in function-word/intervocalic contexts, else TH
            voiced = (i > 0 and i + 2 < n and is_v(chars[i - 1]) and is_v(chars[i + 2])) or (i + 3 == n and chars[i + 2] == "e")
            out.append("D" if voiced else "T")
            i += 2
            continue
        if slice_eq(i, "ph"):
            out.append("f")
            i += 2
            continue
        if slice_eq(i, "wh"):
            out.append("w")
            i += 2
            continue
        if slice_eq(i, "ng"):
            out.append("N")
            i += 2
            continue
        if slice_eq(i, "nk"):
            out.extend(["N", "k"])
            i += 2
            continue
        if slice_eq(i, "ck"):
            out.append("k")
            i += 2
            continue
        if slice_eq(i, "qu"):
            out.extend(["k", "w"])
            i += 2
            continue
        if i == 0 and (slice_eq(i, "kn") or slice_eq(i, "gn")):
            out.append("n")
            i += 2
            continue
        if i == 0 and slice_eq(i, "wr"):
            out.append("r")
            i += 2
            continue
        if slice_eq(i, "gh"):
            # Silent gh after vowel
            if i == 0:
                out.append("g")
            i += 2
            continue

        # Vowel teams & r-controlled vowels
        if slice_eq(i, "ee") or slice_eq(i, "ea"):
            out.append("i")
            i += 2
            continue
        if slice_eq(i, "oo"):
            short = i + 2 < n and chars[i + 2] in "kdt"
            out.append("U" if short else "u")
            i += 2
            continue
        if slice_eq(i, "ai") or slice_eq(i, "ay"):
            out.append("J")
            i += 2
            continue
        if slice_eq(i, "oa"):
            out.append("O")
            i += 2
            continue
        if slice_eq(i, "oi") or slice_eq(i, "oy"):
            out.append("y")
            i += 2
            continue
        if slice_eq(i, "au") or slice_eq(i, "aw"):
            out.append("A")
            i += 2
            continue
        if slice_eq(i, "ou"):
            out.append("@")
            i += 2
            continue
        if slice_eq(i, "ow"):
            end_o = i + 2 == n and n >= 4
            out.append("O" if end_o else "@")
            i += 2
            continue
        if slice_eq(i, "ew") or slice_eq(i, "ue") or slice_eq(i, "ui"):
            out.append("u")
            i += 2
            continue
        if slice_eq(i, "ie"):
            out.append("Y" if i + 2 == n and n <= 4 else "i")
            i += 2
            continue
        if slice_eq(i, "ei") or slice_eq(i, "ey"):
            out.append("J")
            i += 2
            continue
        if slice_eq(i, "ar") and (i + 2 == n or not is_v(chars[i + 2])):
            out.extend(["a", "r"])
            i += 2
            continue
        if (slice_eq(i, "er") or slice_eq(i, "ir") or slice_eq(i, "ur")) and (i + 2 == n or not is_v(chars[i + 2])):
            out.append("e")
            i += 2
            continue
        if slice_eq(i, "or") and (i + 2 == n or not is_v(chars[i + 2])):
            out.extend(["A", "r"])
            i += 2
            continue

        # Silent final 'e' after consonant (e.g. "make", "time", "code")
        if i + 1 == n and chars[i] == "e" and n >= 3 and not is_v(chars[i - 1]):
            # Syllabic -le like "table", "apple"
            if chars[i - 1] == "l" and n >= 4 and not is_v(chars[i - 2]):
                if out and out[-1] == "l":
                    out.pop()
                out.append("L")
            i += 1
            continue

        # Skip doubled consonants (ll, ss, tt, pp, nn, mm, rr, bb, dd, ff, gg, zz)
        if i + 1 < n and chars[i] == chars[i + 1] and not is_v(chars[i]):
            i += 1
            continue

        # Check CVCe (magic silent-e) lengthening
        magic_e = (i + 2 < n and not is_v(chars[i + 1]) and chars[i + 2] == "e"
                   and (i + 3 == n or (i + 4 == n and chars[i + 3] in "sdr")))

        c = chars[i]
        if c == "a":
            if magic_e:
                out.append("J")
            elif i + 1 < n and chars[i + 1] == "l" and (i + 2 == n or not is_v(chars[i + 2])):
                out.append("A")
            else:
                out.append("145")
        elif c == "e":
            out.append("i" if (magic_e or i + 1 == n) else "E")
        elif c == "i":
            out.append("Y" if magic_e else "I")
        elif c == "o":
            out.append("O" if (magic_e or i + 1 == n) else "a")
        elif c == "u":
            if magic_e:
                out.extend(["j", "u"])
            else:
                out.append("^")
        elif c == "y":
            if i == 0:
                out.append("j")
            elif i + 1 == n:
                out.append("Y" if n <= 3 else "i")
            else:
                out.append("I")
        elif c == "b":
            if not (i + 1 == n and i > 0 and chars[i - 1] == "m"):
                out.append("b")
        elif c == "c":
            out.append("s" if (i + 1 < n and chars[i + 1] in "eiy") else "k")
        elif c == "d":
            out.append("d")
        elif c == "f":
            out.append("f")
        elif c == "g":
            soft = i + 1 < n and chars[i + 1] in "eiy" and i > 0
            out.append("G" if soft else "g")
        elif c == "h":
            if i == 0 or (i + 1 < n and is_v(chars[i + 1])):
                out.append("h")
        elif c == "j":
            out.append("G")
        elif c == "k":
            out.append("k")
        elif c == "l":
            out.append("l")
        elif c == "m":
            out.append("m")
        elif c == "n":
            out.append("n")
        elif c == "p":
            out.append("p")
        elif c == "q":
            out.append("k")
        elif c == "r":
            out.append("r")
        elif c == "s":
            z_end = i + 1 == n and i > 0 and is_v(chars[i - 1])
            out.append("z" if z_end else "s")
        elif c == "t":
            out.append("t")
        elif c == "v":
            out.append("v")
        elif c == "w":
            out.append("w")
        elif c == "x":
            if i == 0:
                out.append("z")
            else:
                out.extend(["k", "s"])
        elif c == "z":
            out.append("z")
        i += 1

    # Assign primary stress ':' to the first non-schwa vowel
    stressed = False
    for k, p in enumerate(out):
        if is_vowel_sym(p) and p != "$":
            out[k] = p + ":"
            stressed = True
            break
    if not stressed:
        for k, p in enumerate(out):
            if is_vowel_sym(p):
                out[k] = "^:"
                break
    return out


def _lexicon() -> dict[str, str]:
    """High-frequency & irregular English lexicon in Apple Nashville phonetic alphabet:
    145={AE}, a={AA}, A={AO}, E={EH}, I={IH}, i={IY}, J={EY}, O={OW}, U={UH}, u={UW},
    ^={AH}, $={AX/schwa}, Y={AY}, @={AW}, y={OY}, e={ER}, C={CH}, G={JH}, S={SH}, Z={ZH},
    T={TH}, D={DH}, N={NG}, L={syllabic l}, 164={syllabic n}, R={flap}, ':'=primary stress.
    """
    entries = [
        # Core greetings, pronouns, articles, prepositions, auxiliaries
        ("a", "$"), ("an", "$ n"), ("the", "D $"), ("this", "D I: s"),
        ("that", "D 145: t"), ("these", "D i: z"), ("those", "D O: z"),
        ("i", "Y:"), ("i'm", "Y: m"), ("i've", "Y: v"), ("i'll", "Y: l"), ("i'd", "Y: d"),
        ("you", "j u:"), ("you're", "j U: r"), ("you've", "j u: v"), ("you'll", "j u: l"),
        ("your", "j A: r"), ("yours", "j A: r z"), ("yourself", "j A: r s E: l f"),
        ("he", "h i:"), ("he's", "h i: z"), ("him", "h I: m"), ("his", "h I: z"),
        ("she", "S i:"), ("she's", "S i: z"), ("her", "h e:"), ("hers", "h e: z"),
        ("it", "I: t"), ("it's", "I: t s"), ("its", "I: t s"), ("itself", "I t s E: l f"),
        ("we", "w i:"), ("we're", "w i: r"), ("we've", "w i: v"), ("we'll", "w i: l"),
        ("us", "^: s"), ("our", "@: r"), ("ours", "@: r z"),
        ("they", "D J:"), ("they're", "D E: r"), ("they've", "D J: v"),
        ("them", "D E: m"), ("their", "D E: r"), ("theirs", "D E: r z"),
        ("my", "m Y:"), ("me", "m i:"), ("mine", "m Y: n"), ("myself", "m Y s E: l f"),
        ("who", "h u:"), ("whom", "h u: m"), ("whose", "h u: z"),
        ("what", "w ^: t"), ("what's", "w ^: t s"), ("which", "w I: C"),
        ("where", "w E: r"), ("when", "w E: n"), ("why", "w Y:"), ("how", "h @:"),
        ("is", "I: z"), ("isn't", "I: z 164 t"), ("am", "145: m"),
        ("are", "a: r"), ("aren't", "a: r n t"), ("was", "w ^: z"), ("wasn't", "w ^: z 164 t"),
        ("were", "w e:"), ("weren't", "w e: n t"), ("be", "b i:"), ("been", "b I: n"), ("being", "b i: I N"),
        ("have", "h 145: v"), ("has", "h 145: z"), ("had", "h 145: d"), ("having", "h 145: v I N"),
        ("do", "d u:"), ("does", "d ^: z"), ("did", "d I: d"), ("done", "d ^: n"), ("doing", "d u: I N"),
        ("don't", "d O: n t"), ("doesn't", "d ^: z 164 t"), ("didn't", "d I: d 164 t"),
        ("can", "k 145: n"), ("can't", "k 145: n t"), ("cannot", "k 145: n a t"),
        ("could", "k U: d"), ("couldn't", "k U: d 164 t"),
        ("will", "w I: l"), ("won't", "w O: n t"), ("would", "w U: d"), ("wouldn't", "w U: d 164 t"),
        ("should", "S U: d"), ("shouldn't", "S U: d 164 t"), ("shall", "S 145: l"),
        ("may", "m J:"), ("might", "m Y: t"), ("must", "m ^: s t"),
        ("in", "I: n"), ("on", "a: n"), ("at", "145: t"), ("to", "t u:"), ("for", "f A: r"),
        ("of", "^: v"), ("with", "w I: D"), ("by", "b Y:"), ("from", "f r ^: m"),
        ("up", "^: p"), ("down", "d @: n"), ("out", "@: t"), ("off", "A: f"),
        ("over", "O: v e"), ("under", "^: n d e"), ("into", "I: n t u"), ("onto", "a: n t u"),
        ("about", "$ b @: t"), ("after", "145: f t e"), ("before", "b I f A: r"),
        ("between", "b I t w i: n"), ("through", "T r u:"), ("during", "d U: r I N"),
        ("without", "w I D @: t"), ("within", "w I D I: n"), ("against", "$ g E: n s t"),
        ("among", "$ m ^: N"), ("around", "$ r @: n d"), ("across", "$ k r A: s"),
        ("and", "145: n d"), ("or", "A: r"), ("but", "b ^: t"), ("nor", "n A: r"),
        ("if", "I: f"), ("then", "D E: n"), ("than", "D 145: n"), ("so", "s O:"),
        ("as", "145: z"), ("because", "b I k A: z"), ("while", "w Y: l"),
        ("although", "A l D O:"), ("though", "D O:"), ("until", "^ n t I: l"),
        ("unless", "^ n l E: s"), ("since", "s I: n s"), ("whether", "w E: D e"),
        ("not", "n a: t"), ("no", "n O:"), ("yes", "j E: s"), ("yeah", "j 145:"),
        ("ok", "O k J:"), ("okay", "O k J:"), ("please", "p l i: z"), ("thanks", "T 145: N k s"),
        ("thank", "T 145: N k"), ("sorry", "s a: r i"), ("welcome", "w E: l k $ m"),
        ("hello", "h $ l O:"), ("hi", "h Y:"), ("hey", "h J:"), ("goodbye", "g U d b Y:"), ("bye", "b Y:"),

        # Numbers & ordinals
        ("zero", "z I: r O"), ("one", "w ^: n"), ("two", "t u:"), ("three", "T r i:"),
        ("four", "f A: r"), ("five", "f Y: v"), ("six", "s I: k s"), ("seven", "s E: v $ n"),
        ("eight", "J: t"), ("nine", "n Y: n"), ("ten", "t E: n"), ("eleven", "I l E: v $ n"),
        ("twelve", "t w E: l v"), ("thirteen", "T e: t i: n"), ("fourteen", "f A: r t i: n"),
        ("fifteen", "f I f t i: n"), ("sixteen", "s I k s t i: n"), ("seventeen", "s E v $ n t i: n"),
        ("eighteen", "J t i: n"), ("nineteen", "n Y n t i: n"), ("twenty", "t w E: n t i"),
        ("thirty", "T e: R i"), ("forty", "f A: r R i"), ("fifty", "f I: f t i"),
        ("sixty", "s I: k s t i"), ("seventy", "s E: v $ n t i"), ("eighty", "J: R i"),
        ("ninety", "n Y: n t i"), ("hundred", "h ^: n d r $ d"), ("thousand", "T @: z $ n d"),
        ("million", "m I: l j $ n"), ("billion", "b I: l j $ n"),
        ("first", "f e: s t"), ("second", "s E: k $ n d"), ("third", "T e: d"),
        ("fourth", "f A: r T"), ("fifth", "f I: f T"), ("eighth", "J: t T"),
        ("ninth", "n Y: n T"), ("twelfth", "t w E: l f T"), ("oh", "O:"),

        # Common tech, Apple, Siri, audio & programming words
        ("siri", "s I: r i"), ("apple", "145: p L"), ("macos", "m 145: k O E: s"),
        ("mac", "m 145: k"), ("iphone", "Y: f O n"), ("ipad", "Y: p 145 d"),
        ("rust", "r ^: s t"), ("linux", "l I: n $ k s"), ("windows", "w I: n d O z"),
        ("cross", "k r A: s"), ("platform", "p l 145: t f A r m"),
        ("voice", "v y: s"), ("voices", "v y: s I z"), ("speech", "s p i: C"),
        ("audio", "A: R i O"), ("sound", "s @: n d"), ("wave", "w J: v"),
        ("wav", "w 145: v"), ("file", "f Y: l"), ("files", "f Y: l z"),
        ("folder", "f O: l d e"), ("command", "k $ m 145: n d"), ("say", "s J:"),
        ("says", "s E: z"), ("said", "s E: d"), ("saying", "s J: I N"),
        ("speak", "s p i: k"), ("speaking", "s p i: k I N"), ("spoken", "s p O: k $ n"),
        ("text", "t E: k s t"), ("neural", "n U: r $ l"), ("network", "n E: t w e k"),
        ("model", "m a: R L"), ("models", "m a: R L z"), ("engine", "E: n G I n"),
        ("system", "s I: s t $ m"), ("computer", "k $ m p j u: R e"),
        ("program", "p r O: g r 145 m"), ("code", "k O: d"), ("binary", "b Y: n E r i"),
        ("native", "n J: R I v"), ("pure", "p j U: r"), ("fast", "f 145: s t"),
        ("synthesize", "s I: n T $ s Y z"), ("synthesis", "s I: n T $ s I s"),
        ("synthesizer", "s I: n T $ s Y z e"), ("phoneme", "f O: n i m"),
        ("phonemes", "f O: n i m z"), ("sample", "s 145: m p L"), ("samples", "s 145: m p L z"),
        ("rate", "r J: t"), ("output", "@: t p U t"), ("input", "I: n p U t"),
        ("result", "r I z ^: l t"), ("running", "r ^: n I N"), ("run", "r ^: n"),
        ("works", "w e: k s"), ("work", "w e: k"), ("working", "w e: k I N"),
        ("test", "t E: s t"), ("testing", "t E: s t I N"), ("demo", "d E: m O"),
        ("default", "d I f A: l t"), ("version", "v e: Z $ n"), ("build", "b I: l d"),
        ("built", "b I: l t"), ("compile", "k $ m p Y: l"), ("compiled", "k $ m p Y: l d"),
        ("process", "p r a: s E s"), ("trace", "t r J: s"), ("memory", "m E: m e i"),
        ("weight", "w J: t"), ("weights", "w J: t s"), ("matrix", "m J: t r I k s"),
        ("tensor", "t E: n s e"), ("encoder", "E n k O: R e"), ("decoder", "d I k O: R e"),
        ("vocoder", "v O k O: R e"), ("mel", "m E: l"), ("spectrogram", "s p E: k t r $ g r 145 m"),
        ("server", "s e: v e"), ("client", "k l Y: $ n t"), ("device", "d I v Y: s"),
        ("local", "l O: k L"), ("offline", "A: f l Y n"), ("online", "a: n l Y n"),
        ("data", "d J: R $"), ("language", "l 145: N g w I G"), ("english", "I: N g l I S"),
        ("russian", "r ^: S $ n"), ("machine", "m $ S i: n"), ("learning", "l e: n I N"),
        ("artificial", "a r R $ f I: S L"), ("intelligence", "I n t E: l $ G $ n s"),
        ("assistant", "$ s I: s t $ n t"), ("dictation", "d I k t J: S $ n"),
        ("settings", "s E: R I N z"), ("accessibility", "145 k s E s $ b I: l $ R i"),

        # Top ~350 common & irregular everyday English words
        ("world", "w e: l d"), ("word", "w e: d"), ("words", "w e: d z"),
        ("time", "t Y: m"), ("year", "j I: r"), ("years", "j I: r z"),
        ("people", "p i: p L"), ("way", "w J:"), ("day", "d J:"), ("days", "d J: z"),
        ("man", "m 145: n"), ("men", "m E: n"), ("woman", "w U: m $ n"), ("women", "w I: m $ n"),
        ("child", "C Y: l d"), ("children", "C I: l d r $ n"),
        ("thing", "T I: N"), ("things", "T I: N z"), ("life", "l Y: f"), ("lives", "l Y: v z"),
        ("hand", "h 145: n d"), ("part", "p a: r t"), ("place", "p l J: s"),
        ("case", "k J: s"), ("week", "w i: k"), ("company", "k ^: m p $ n i"),
        ("group", "g r u: p"), ("problem", "p r a: b l $ m"), ("fact", "f 145: k t"),
        ("number", "n ^: m b e"), ("night", "n Y: t"), ("point", "p y: n t"),
        ("home", "h O: m"), ("water", "w A: R e"), ("room", "r u: m"),
        ("mother", "m ^: D e"), ("father", "f a: D e"), ("area", "E: r i $"),
        ("money", "m ^: n i"), ("story", "s t A: r i"), ("month", "m ^: n T"),
        ("lot", "l a: t"), ("right", "r Y: t"), ("study", "s t ^: R i"),
        ("book", "b U: k"), ("eye", "Y:"), ("eyes", "Y: z"), ("job", "G a: b"),
        ("business", "b I: z n $ s"), ("issue", "I: S u"), ("side", "s Y: d"),
        ("kind", "k Y: n d"), ("head", "h E: d"), ("house", "h @: s"),
        ("service", "s e: v I s"), ("friend", "f r E: n d"), ("friends", "f r E: n d z"),
        ("power", "p @: e"), ("hour", "@: e"), ("hours", "@: e z"),
        ("game", "g J: m"), ("line", "l Y: n"), ("end", "E: n d"),
        ("member", "m E: m b e"), ("law", "l A:"), ("car", "k a: r"),
        ("city", "s I: R i"), ("community", "k $ m j u: n $ R i"), ("name", "n J: m"),
        ("president", "p r E: z $ d $ n t"), ("team", "t i: m"), ("minute", "m I: n $ t"),
        ("idea", "Y d i: $"), ("kid", "k I: d"), ("body", "b a: R i"),
        ("information", "I n f e m J: S $ n"), ("back", "b 145: k"), ("parent", "p E: r $ n t"),
        ("face", "f J: s"), ("others", "^: D e z"), ("other", "^: D e"), ("another", "$ n ^: D e"),
        ("level", "l E: v L"), ("office", "A: f I s"), ("door", "d A: r"),
        ("health", "h E: l T"), ("person", "p e: s $ n"), ("art", "a: r t"),
        ("war", "w A: r"), ("history", "h I: s t e i"), ("party", "p a: r R i"),
        ("change", "C J: n G"), ("morning", "m A: r n I N"), ("reason", "r i: z $ n"),
        ("research", "r i: s e C"), ("girl", "g e: l"), ("guy", "g Y:"),
        ("moment", "m O: m $ n t"), ("air", "E: r"), ("teacher", "t i: C e"),
        ("force", "f A: r s"), ("education", "E G $ k J: S $ n"),
        ("music", "m j u: z I k"), ("weather", "w E: D e"), ("today", "t $ d J:"),
        ("tomorrow", "t $ m a: r O"), ("yesterday", "j E: s t e d J"),
        ("now", "n @:"), ("here", "h I: r"), ("there", "D E: r"), ("there's", "D E: r z"),
        ("very", "v E: r i"), ("just", "G ^: s t"), ("only", "O: n l i"),
        ("also", "A: l s O"), ("well", "w E: l"), ("even", "i: v $ n"),
        ("still", "s t I: l"), ("never", "n E: v e"), ("always", "A: l w J z"),
        ("often", "A: f $ n"), ("really", "r I: l i"), ("already", "A l r E: R i"),
        ("together", "t $ g E: D e"), ("again", "$ g E: n"), ("almost", "A: l m O s t"),
        ("enough", "I n ^: f"), ("probably", "p r a: b $ b l i"), ("actually", "145: k C u $ l i"),
        ("especially", "$ s p E: S L i"), ("usually", "j u: Z u $ l i"),
        ("all", "A: l"), ("some", "s ^: m"), ("any", "E: n i"), ("many", "m E: n i"),
        ("much", "m ^: C"), ("more", "m A: r"), ("most", "m O: s t"),
        ("few", "f j u:"), ("several", "s E: v r $ l"), ("both", "b O: T"),
        ("each", "i: C"), ("every", "E: v r i"), ("everything", "E: v r i T I N"),
        ("everyone", "E: v r i w ^ n"), ("something", "s ^: m T I N"),
        ("someone", "s ^: m w ^ n"), ("nothing", "n ^: T I N"), ("anything", "E: n i T I N"),
        ("such", "s ^: C"), ("own", "O: n"), ("same", "s J: m"),
        ("good", "g U: d"), ("better", "b E: R e"), ("best", "b E: s t"),
        ("bad", "b 145: d"), ("worse", "w e: s"), ("worst", "w e: s t"),
        ("new", "n u:"), ("old", "O: l d"), ("great", "g r J: t"),
        ("big", "b I: g"), ("small", "s m A: l"), ("large", "l a: r G"),
        ("little", "l I: R L"), ("long", "l A: N"), ("short", "S A: r t"),
        ("high", "h Y:"), ("low", "l O:"), ("early", "e: l i"), ("late", "l J: t"),
        ("young", "j ^: N"), ("different", "d I: f r $ n t"), ("important", "I m p A: r t 164 t"),
        ("public", "p ^: b l I k"), ("possible", "p a: s $ b L"), ("able", "J: b L"),
        ("sure", "S U: r"), ("true", "t r u:"), ("false", "f A: l s"),
        ("real", "r I: l"), ("free", "f r i:"), ("full", "f U: l"),
        ("open", "O: p $ n"), ("close", "k l O: s"), ("clear", "k l I: r"),
        ("easy", "i: z i"), ("hard", "h a: r d"), ("simple", "s I: m p L"),
        ("ready", "r E: R i"), ("whole", "h O: l"), ("special", "s p E: S L"),
        ("human", "h j u: m $ n"), ("natural", "n 145: C r $ l"), ("beautiful", "b j u: R $ f L"),
        ("wonderful", "w ^: n d e f L"), ("happy", "h 145: p i"), ("nice", "n Y: s"),
        ("quick", "k w I: k"), ("brown", "b r @: n"), ("fox", "f a: k s"),
        ("jumps", "G ^: m p s"), ("lazy", "l J: z i"), ("dog", "d A: g"),

        # Common verbs (especially irregular ones!)
        ("go", "g O:"), ("goes", "g O: z"), ("going", "g O: I N"), ("went", "w E: n t"), ("gone", "g A: n"),
        ("get", "g E: t"), ("gets", "g E: t s"), ("got", "g a: t"), ("getting", "g E: R I N"),
        ("make", "m J: k"), ("makes", "m J: k s"), ("made", "m J: d"), ("making", "m J: k I N"),
        ("know", "n O:"), ("knows", "n O: z"), ("knew", "n u:"), ("known", "n O: n"),
        ("think", "T I: N k"), ("thought", "T A: t"), ("take", "t J: k"), ("took", "t U: k"), ("taken", "t J: k $ n"),
        ("see", "s i:"), ("saw", "s A:"), ("seen", "s i: n"),
        ("come", "k ^: m"), ("comes", "k ^: m z"), ("came", "k J: m"), ("coming", "k ^: m I N"),
        ("want", "w a: n t"), ("wants", "w a: n t s"), ("wanted", "w a: n t I d"),
        ("look", "l U: k"), ("use", "j u: z"), ("uses", "j u: z I z"), ("used", "j u: z d"), ("using", "j u: z I N"),
        ("find", "f Y: n d"), ("found", "f @: n d"), ("give", "g I: v"), ("gave", "g J: v"), ("given", "g I: v $ n"),
        ("tell", "t E: l"), ("told", "t O: l d"), ("call", "k A: l"), ("try", "t r Y:"), ("tried", "t r Y: d"),
        ("ask", "145: s k"), ("need", "n i: d"), ("feel", "f i: l"), ("felt", "f E: l t"),
        ("become", "b I k ^: m"), ("became", "b I k J: m"), ("leave", "l i: v"), ("left", "l E: f t"),
        ("put", "p U: t"), ("mean", "m i: n"), ("meant", "m E: n t"),
        ("keep", "k i: p"), ("kept", "k E: p t"), ("let", "l E: t"), ("let's", "l E: t s"),
        ("begin", "b I g I: n"), ("began", "b I g 145: n"), ("seem", "s i: m"),
        ("help", "h E: l p"), ("talk", "t A: k"), ("turn", "t e: n"), ("start", "s t a: r t"),
        ("show", "S O:"), ("hear", "h I: r"), ("heard", "h e: d"), ("play", "p l J:"),
        ("move", "m u: v"), ("live", "l I: v"), ("believe", "b I l i: v"),
        ("hold", "h O: l d"), ("held", "h E: l d"), ("bring", "b r I: N"), ("brought", "b r A: t"),
        ("happen", "h 145: p $ n"), ("write", "r Y: t"), ("wrote", "r O: t"), ("written", "r I: t 164"),
        ("provide", "p r $ v Y: d"), ("sit", "s I: t"), ("sat", "s 145: t"),
        ("stand", "s t 145: n d"), ("stood", "s t U: d"), ("lose", "l u: z"), ("lost", "l A: s t"),
        ("pay", "p J:"), ("paid", "p J: d"), ("meet", "m i: t"), ("met", "m E: t"),
        ("include", "I n k l u: d"), ("continue", "k $ n t I: n j u"), ("set", "s E: t"),
        ("learn", "l e: n"), ("lead", "l i: d"), ("led", "l E: d"),
        ("understand", "^ n d e s t 145: n d"), ("watch", "w a: C"), ("follow", "f a: l O"),
        ("stop", "s t a: p"), ("create", "k r i J: t"), ("read", "r i: d"),
        ("allow", "$ l @:"), ("add", "145: d"), ("spend", "s p E: n d"), ("spent", "s p E: n t"),
        ("grow", "g r O:"), ("grew", "g r u:"), ("walk", "w A: k"), ("win", "w I: n"), ("won", "w ^: n"),
        ("offer", "A: f e"), ("remember", "r I m E: m b e"), ("love", "l ^: v"),
        ("consider", "k $ n s I: R e"), ("appear", "$ p I: r"), ("buy", "b Y:"), ("bought", "b A: t"),
        ("wait", "w J: t"), ("serve", "s e: v"), ("die", "d Y:"), ("send", "s E: n d"), ("sent", "s E: n t"),
        ("expect", "I k s p E: k t"), ("stay", "s t J:"), ("fall", "f A: l"), ("fell", "f E: l"),
        ("cut", "k ^: t"), ("reach", "r i: C"), ("kill", "k I: l"), ("remain", "r I m J: n"),
        ("suggest", "s $ g G E: s t"), ("raise", "r J: z"), ("pass", "p 145: s"),
        ("sell", "s E: l"), ("sold", "s O: l d"), ("require", "r I k w Y: e"),
        ("report", "r I p A: r t"), ("decide", "d I s Y: d"), ("pull", "p U: l"),
        ("break", "b r J: k"), ("broke", "b r O: k"), ("broken", "b r O: k $ n"),
        ("choose", "C u: z"), ("chose", "C O: z"), ("draw", "d r A:"), ("drew", "d r u:"),
        ("drive", "d r Y: v"), ("drove", "d r O: v"), ("eat", "i: t"), ("ate", "J: t"),
        ("fly", "f l Y:"), ("flew", "f l u:"), ("forget", "f e g E: t"), ("forgot", "f e g a: t"),
        ("rewrite", "r i r Y: t"), ("port", "p A: r t"), ("portable", "p A: r R $ b L"),
        ("load", "l O: d"), ("save", "s J: v"), ("listen", "l I: s $ n"),
        ("mister", "m I: s t e"), ("missus", "m I: s $ z"), ("doctor", "d a: k t e"),
        ("percent", "p e s E: n t"), ("dollar", "d a: l e"), ("dollars", "d a: l e z"),
        ("versus", "v e: s $ s"), ("example", "I g z 145: m p L"),
        ("question", "k w E: s C $ n"), ("answer", "145: n s e"),
        ("seconds", "s E: k $ n d z"), ("minutes", "m I: n $ t s"),
        ("anywhere", "E: n i w E r"), ("everywhere", "E: v r i w E r"),
        ("somewhere", "s ^: m w E r"), ("nowhere", "n O: w E r"),
        ("directly", "d e E: k t l i"),
        ("completely", "k $ m p l i: t l i"), ("automatically", "A R $ m 145: R I k l i"),
    ]
    return dict(entries)


LEXICON = _lexicon()
