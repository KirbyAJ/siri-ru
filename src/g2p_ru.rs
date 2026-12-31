//! Russian text to the phonemes of Siri's Russian voice.

// ============================================================================
// Russian Text Normalization & Grapheme-to-Phoneme for Siri's ru-RU neural voices
//
// Alphabet = the `phone_map` of the Siri Yelena / Aleksei assets (Nuance Vocalizer's
// "Milena" internal phone set), decoded from the tables shipped with the voice
// (`phonmap_rur_milena` in clc_rur_milena_cfg3.dat, `uselect_milena_full.dat`, `phbk`):
//
//   vowels     a  A  e  E  i  y  $  ^  I  @  o  O  u  U  J  Y      (H: see below)
//   consonants hard  p b t d k g f v s z x m n l r h(ɣ)  Z(ж) S(ш) c(ц)
//              soft  P B T D K G F V C w X M N L R        Q(ч) W(щ)  j(й)
//
// Which symbol a vowel gets is allophonic.  The rules below were derived by matching
// Apple's own audio (about 1,900 words synthesised by Siri and compared frame by frame):
//
//   stressed    а -> a, or A after a soft consonant      о -> o     ё -> O     э -> E
//               е -> e, or E after ж ш ц                 и -> i, or y after ж ш
//               ы -> y                                   у -> u, or U after a soft consonant
//   unstressed  о/а -> ^ directly before the stress, @ elsewhere
//               е/и -> $ after a soft consonant; I after ж ш ц, or word-initially right
//                      before the stress (извините)
//               я -> y after a soft consonant, $ after a hard one, I word-finally
//               ы -> I                  у/ю -> J after a hard consonant, Y after a soft one
//               е/я/ю right behind another vowel keep only their /j/ (делает -> "j t")
//               word-final е/я after a vowel or й are a plain "I" with no /j/ at all
//               (большое -> "o I", новая -> "@ I"), and that written й is silent
//   consonants  soften before soft vowels; т/д/с/з/н also before a soft dental or ч/щ
//               (идти, жизнь);  voicing assimilates and is lost word-finally
//   spelling    doubled с/з/ш/ж/н/р are long (two phones);  -ого/-его -> -ово/-ево;
//               -тся/-ться -> -ца;  silent consonants in стл/стн/здн/нтск/нтств;
//               сч/зч -> щ;  plural -ете after a vowel drops its final е (делаете)
//   е as э      in the words and stems of `assets/hard-e-ru.txt` (моде́ль, се́кс) the е is
//               э: the consonant before it stays hard, and it is E or I as that letter is
//   е as ё      the е an LLM writes where the voice says ё (надежный, пошел, поет, трех)
//               is said with the ё the stress dictionary has for the word; which words
//               keep their е (все, осел) and which are said with ё whatever the rule reads
//               is `assets/e-to-yo-ru-overrides.txt`
//
// Apple uses `H` for the first vowel of a handful of words (тот, москва); the rules never
// produce it, those words sit in the measured table instead.
//
// Stress comes from explicit marks ('+' after a vowel, or U+0301), then the overrides
// (`stress-ru-overrides.txt`), ё, and the generated dictionary (`stress-ru.txt`, about 3.2
// million forms; see README.md); suffix rules only guess a word none of them has.  A second
// table holds measured pronunciations of words the rules do not reproduce.  What is guessed
// may be wrong — mark it in the text when it matters.
//
// Token layout mirrors Apple's `neural_adapter` output (verified with the SiriAUSP log):
//   words joined by `#`, clause punctuation wrapped as `# , #`, sentence ends `# . ~`:
//     "Привет, мир!"  ->  p R $ V e t # , # M i r # ! ~      (no leading `#`)
// ============================================================================

use std::borrow::Cow;
use std::collections::HashMap;

const SOFT_CONS: &str = "PBTDKGFVCwXMLNRWQj";
const VOICED_OBS: &str = "bBgGdDvVzwZh";
const VOICELESS_OBS: &str = "pPkKtTfFsCxXSWcQ";

/// Prepositions whose last consonant is a voiced obstruent.  Spoken with the word
/// after it, it is devoiced only before a voiceless obstruent of that word (в темнице,
/// без друга) and keeps its voice everywhere else (в облаках, из дома, под ним), as
/// Apple's voice says them (measured against `say`).
const KEEPS_VOICE: &[&str] = &["в", "из", "без", "под", "над", "об"];

/// A chunk is closed at the next punctuation mark once it is this long, and a stretch
/// without any mark is cut at a word boundary `CUT_CHUNK` phonemes before that: the
/// acoustic model takes 251 phonemes.
const LONG_CHUNK: usize = 225;
const CUT_CHUNK: usize = 244;
/// A chunk too long for the model is cut back to its last clause mark only when the
/// part before the mark is at least this long.
const SPLIT_HEAD: usize = 80;

/// Splits normalized text into synthesis chunks, one per sentence (a sentence ends at
/// `.`, `!` or `?`; a line break is a word boundary like a space, as in Apple's own
/// reading), longer ones at punctuation, each a complete phoneme sequence ending in `~`.
pub fn text_to_chunks(text: &str, phone_map: &HashMap<String, i32>) -> Vec<Vec<String>> {
    let toks = tokenize_ru(&normalize_ru(text));
    // what every word is spelled like when it is spoken: Cyrillic words as they are,
    // words in Latin letters in Russian letters with their stress marked
    let spelled: Vec<Option<String>> = toks
        .iter()
        .map(|t| match t {
            RuToken::Word(w) => Some(w.clone()),
            RuToken::Latin(w) => latin_spelling(w),
            RuToken::Punct(_) => None,
        })
        .collect();

    // pass 1: stress location of every word (needed for clitic reduction in pass 2)
    let mut first_stressed: Vec<bool> = Vec::new();
    for w in spelled.iter().flatten() {
        let (chars, explicit) = clean_word(w);
        let word: String = chars.iter().collect();
        // the е an LLM wrote where ё belongs (надежный -> надёжный); the stress of the
        // corrected word is what the rules read
        let word = match super::e_to_yo::fix(&word) {
            Cow::Borrowed(_) => word,
            Cow::Owned(said) => said,
        };
        first_stressed.push(ru_stress_index(&chars, explicit, &word) == Some(0));
    }

    // pass 2: the phonemes of every word
    let mut wi = 0usize;
    let mut word_phones: Vec<Option<Vec<String>>> = spelled
        .iter()
        .enumerate()
        .map(|(ti, s)| {
            let w = s.as_ref()?;
            // stress of the next word (None when a boundary follows)
            let mut next = None;
            for s in spelled.iter().skip(ti + 1) {
                match s {
                    Some(_) => {
                        next = Some(first_stressed[wi + 1]);
                        break;
                    }
                    None => break, // punctuation: a boundary
                }
            }
            wi += 1;
            Some(
                word_to_ru_phones(w, next)
                    .into_iter()
                    .filter(|p| phone_map.contains_key(*p))
                    .map(|p| p.to_string())
                    .collect::<Vec<_>>(),
            )
        })
        .collect();

    // A preposition is spoken with the word after it, so its last consonant is devoiced
    // only before a voiceless obstruent of that word (в темнице): the word-final devoicing
    // of `word_to_ru_phones` does not know what comes next.
    for ti in 0..toks.len().saturating_sub(1) {
        let RuToken::Word(w) = &toks[ti] else { continue };
        if !KEEPS_VOICE.contains(&w.to_lowercase().as_str()) {
            continue;
        }
        let (before, after) = word_phones.split_at_mut(ti + 1);
        let (Some(Some(phones)), Some(Some(following))) = (before.last_mut(), after.first()) else {
            continue;
        };
        let keeps = match (phones.last(), following.first()) {
            (Some(last), Some(f)) => !voice(last).is_empty() && !f.chars().all(|c| VOICELESS_OBS.contains(c)),
            _ => false,
        };
        if keeps {
            let last = phones.last_mut().expect("phones is not empty");
            *last = voice(last).to_string();
        }
    }

    // pass 3: assembly
    let mut chunks: Vec<Vec<String>> = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    let mut has_word = false;
    let close = |cur: &mut Vec<String>, chunks: &mut Vec<Vec<String>>| {
        if !cur.is_empty() {
            cur.push("~".to_string());
            chunks.push(std::mem::take(cur));
        }
    };
    let push_punct = |cur: &mut Vec<String>, p: char, phone_map: &HashMap<String, i32>| {
        if cur.last().map(|s| s.as_str()) != Some("#") {
            cur.push("#".to_string());
        }
        let ps = p.to_string();
        if phone_map.contains_key(&ps) {
            cur.push(ps);
        }
    };
    // Cuts a chunk that grew too long back to its last clause mark when it can: the text
    // after the mark stays in `cur` and goes on as the next chunk (returns `true`).
    // Otherwise nothing is moved and the caller ends the chunk where it is.
    let split_at_mark = |cur: &mut Vec<String>, chunks: &mut Vec<Vec<String>>, mark: Option<usize>| -> bool {
        match mark {
            // the head before the mark is long enough to stand alone, and a word follows the mark
            Some(m) if m >= SPLIT_HEAD && m + 2 < cur.len() => {
                let mut head = cur[..=m].to_vec();
                head.push("~".to_string());
                chunks.push(head);
                *cur = cur[m + 2..].to_vec(); // past the `#` that follows the mark
                true
            }
            _ => false,
        }
    };
    let mut last_mark: Option<usize> = None;
    for (ti, word) in word_phones.iter().enumerate() {
        match word {
            Some(phones) if !phones.is_empty() => {
                if has_word && cur.len() + phones.len() + 5 > CUT_CHUNK {
                    if split_at_mark(&mut cur, &mut chunks, last_mark) {
                        has_word = true; // the text after the mark is the chunk going on
                    } else {
                        push_punct(&mut cur, ',', phone_map); // the comma that ends an overlong clause
                        close(&mut cur, &mut chunks);
                        has_word = false;
                    }
                    last_mark = None;
                }
                if has_word && cur.last().map(|s| s.as_str()) != Some("#") {
                    cur.push("#".to_string()); // word boundary, or closing `#` of `# , #`
                }
                cur.extend_from_slice(phones);
                has_word = true;
            }
            _ => {
                if !has_word {
                    continue;
                }
                let RuToken::Punct(p) = &toks[ti] else { continue };
                push_punct(&mut cur, *p, phone_map);
                if matches!(p, '.' | '!' | '?') || cur.len() > LONG_CHUNK {
                    close(&mut cur, &mut chunks);
                    has_word = false;
                    last_mark = None;
                } else if matches!(p, ',' | ':' | ';') {
                    last_mark = Some(cur.len() - 1); // the mark just pushed
                }
            }
        }
    }
    if has_word {
        push_punct(&mut cur, '.', phone_map);
        close(&mut cur, &mut chunks);
    }
    chunks
}

enum RuToken {
    Word(String),
    /// A word in Latin letters: said in English, with a Russian accent.
    Latin(String),
    Punct(char),
}

trait CyrillicChar {
    fn is_cyrillic(&self) -> bool;
}
impl CyrillicChar for char {
    fn is_cyrillic(&self) -> bool {
        ('\u{0400}'..='\u{04FF}').contains(self)
    }
}

fn tokenize_ru(s: &str) -> Vec<RuToken> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in s.chars() {
        if c.is_ascii_alphanumeric() || c == '\'' {
            if c.is_ascii_alphabetic() {
                // a word in Latin letters; a Cyrillic word before it is finished here
                if cur.contains(|x: char| x.is_cyrillic()) {
                    out.push(RuToken::Word(std::mem::take(&mut cur)));
                }
                cur.push(c);
            }
            continue;
        }
        if !cur.is_empty() && cur.chars().all(|x| x.is_ascii_alphabetic() || x == '\'') {
            out.push(RuToken::Latin(std::mem::take(&mut cur)));
        }
        if c.is_cyrillic() || c == '\u{0301}' || c == '\u{00B4}' {
            cur.push(c);
        } else if c == '+' && !cur.is_empty() {
            cur.push(c); // stress mark attached to a word: "молоко+"
        } else {
            if !cur.is_empty() {
                out.push(RuToken::Word(std::mem::take(&mut cur)));
            }
            if matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | '—' | '–' | '…') {
                out.push(RuToken::Punct(if matches!(c, '—' | '–' | '…') { ',' } else { c }));
            }
        }
    }
    if !cur.is_empty() {
        if cur.chars().all(|x| x.is_ascii_alphabetic() || x == '\'') {
            out.push(RuToken::Latin(cur));
        } else {
            out.push(RuToken::Word(cur));
        }
    }
    out
}

fn normalize_ru(input: &str) -> String {
    let s = input
        .replace('\n', " ") // a line break separates words; only punctuation ends a sentence
        .replace('\r', "")
        // an ellipsis is one pause, like a comma (Apple's `say` pauses 0.26 s there), not
        // the end of a sentence
        .replace("...", " … ")
        .replace(" + ", " плюс ")
        .replace(" - ", " минус ")
        .replace('%', " процентов ")
        .replace('₽', " рублей ")
        .replace('$', " долларов ")
        .replace('&', " и ")
        .replace('=', " равно ");

    // Latin names Russians have their own words for; matched as whole words further
    // down, never inside another word (OpenAI is not Open + AI)
    const NAMES: &[(&str, &str)] = &[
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
    ];

    // Expand digits to Russian words.  Words in Latin letters stay as they are: the
    // tokenizer hands them to the English front-end, which is how Siri's Russian voices
    // say them - in English, with a Russian accent.
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len() + 32);
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            let num_s: String = chars[start..i].iter().collect();
            if let Ok(n) = num_s.parse::<u64>() {
                out.push(' ');
                out.push_str(&ru_number_to_words(n));
                out.push(' ');
            }
            continue;
        }
        // a separator with digits on both sides belongs to a number, not to the sentence:
        // "14.5" -> "четырнадцать точка пять", "2,5" -> "два запятая пять"
        if matches!(chars[i], '.' | ',')
            && i > 0
            && i + 1 < chars.len()
            && chars[i - 1].is_ascii_digit()
            && chars[i + 1].is_ascii_digit()
        {
            out.push_str(if chars[i] == '.' { " точка " } else { " запятая " });
            i += 1;
            continue;
        }
        if chars[i].is_ascii_alphabetic() && !out.ends_with(|c: char| c.is_ascii_alphanumeric()) {
            let rest: Vec<char> = chars[i..].iter().map(|c| c.to_ascii_lowercase()).collect();
            let name = NAMES.iter().find(|(lat, _)| {
                let lat: Vec<char> = lat.chars().map(|c| c.to_ascii_lowercase()).collect();
                let inside = rest.get(lat.len()).map_or(false, |c| c.is_ascii_alphanumeric());
                !inside && rest.starts_with(&lat)
            });
            if let Some((lat, ru)) = name {
                out.push(' ');
                out.push_str(ru);
                out.push(' ');
                i += lat.chars().count();
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// A word in Latin letters, the way Siri's Russian voices say English: with the English
/// pronunciation, written in Russian letters and with the stress marked, so that the
/// Russian letter-to-sound rules speak it - English with a Russian accent.  The English
/// front-end supplies the phonemes; a stressed vowel carries a `:` there.
fn latin_spelling(word: &str) -> Option<String> {
    if word.eq_ignore_ascii_case("the") {
        return Some("з+э".to_string()); // the article has its own received Russian form
    }
    let mut out = String::new();
    for p in super::g2p_en::latin_word_phones(word) {
        let (base, stressed) = match p.strip_suffix(':') {
            Some(base) => (base, true),
            None => (p.as_str(), false),
        };
        out.push_str(match (base, stressed) {
            // vowels: the nearest Russian vowel; diphthongs keep both of their vowels
            ("145", true) => "э+", // cat
            ("a", true) => "о+", // cot
            ("^", true) => "а+", // cut
            ("U", true) => "у+", // book
            ("e", true) => "ёр", // bird, word, server: stressed like ё, and the r is heard in Russian
            ("E", true) => "э+", // bed
            ("i" | "I", true) => "и+", // seat, sit
            ("u", true) => "у+", // computer
            ("A", true) => "а+", // water
            ("Y", true) => "а+й", // white
            ("J", true) => "э+й", // day
            ("O", true) => "о+у", // go
            ("y", true) => "о+й", // boy
            ("@", true) => "а+у", // now
            ("$", false) | ("@", false) | ("^", false) | ("a", false) => "а",
            ("e", false) => "ер", // the -er of computer
            ("I" | "i" | "y", false) => "и",
            ("u", false) => "у",
            ("O", false) => "оу",
            ("J", false) => "ей",
            // consonants; English th and w have no Russian counterpart
            ("p" | "P", _) => "п",
            ("b", _) => "б",
            ("t" | "146" | "R", _) => "т", // R: the flapped t of water
            ("d" | "164", _) => "д",
            ("k" | "K", _) => "к",
            ("g", _) => "г",
            ("f", _) => "ф",
            ("v", _) => "в",
            ("T", _) => "с", // thanks
            ("D", _) => "д", // this
            ("s", _) => "с",
            ("z", _) => "з",
            ("S", _) => "ш",
            ("Z", _) => "ж",
            ("C", _) => "ч",
            ("G", _) => "дж",
            ("h", _) => "х",
            ("r", _) => "р",
            ("l" | "L", _) => "л",
            ("w", _) => "в",
            ("j", _) => "й",
            ("m", _) => "м",
            ("n" | "N", _) => "н",
            _ => "", // the glottal stop of "button"
        });
    }
    (!out.is_empty()).then_some(out)
}

fn ru_number_to_words(n: u64) -> String {
    const ONES: [&str; 20] = [
        "ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять",
        "десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать", "пятнадцать",
        "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать",
    ];
    const TENS: [&str; 10] = [
        "", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят",
        "восемьдесят", "девяносто",
    ];
    const HUNDREDS: [&str; 10] = [
        "", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот",
        "восемьсот", "девятьсот",
    ];
    if n < 20 {
        return ONES[n as usize].to_string();
    }
    if n < 100 {
        let t = TENS[(n / 10) as usize];
        let r = n % 10;
        return if r == 0 { t.to_string() } else { format!("{} {}", t, ONES[r as usize]) };
    }
    if n < 1000 {
        let h = HUNDREDS[(n / 100) as usize];
        let r = n % 100;
        return if r == 0 { h.to_string() } else { format!("{} {}", h, ru_number_to_words(r)) };
    }
    /// Slavic plural form after a count ("миллион / миллиона / миллионов").
    fn plural<'a>(n: u64, one: &'a str, few: &'a str, many: &'a str) -> &'a str {
        match (n % 100, n % 10) {
            (11..=14, _) => many,
            (_, 1) => one,
            (_, 2..=4) => few,
            _ => many,
        }
    }
    // тысяча is feminine: "двадцать одна тысяча", "сто две тысячи"
    let feminine = |s: String| {
        let mut s = s;
        for (m, f) in [("один", "одна"), ("два", "две")] {
            if s == m || s.ends_with(&format!(" {}", m)) {
                s.truncate(s.len() - m.len());
                s.push_str(f);
                break;
            }
        }
        s
    };
    if n < 1_000_000 {
        let th = n / 1000;
        let r = n % 1000;
        let th_w = format!(
            "{} {}",
            feminine(ru_number_to_words(th)),
            plural(th, "тысяча", "тысячи", "тысяч")
        );
        return if r == 0 { th_w } else { format!("{} {}", th_w, ru_number_to_words(r)) };
    }
    const SCALES: [(&str, &str, &str, u64); 5] = [
        ("миллион", "миллиона", "миллионов", 1_000_000),
        ("миллиард", "миллиарда", "миллиардов", 1_000_000_000),
        ("триллион", "триллиона", "триллионов", 1_000_000_000_000),
        ("квадриллион", "квадриллиона", "квадриллионов", 1_000_000_000_000_000),
        ("квинтиллион", "квинтиллиона", "квинтиллионов", 1_000_000_000_000_000_000),
    ];
    let (one, few, many, base) = SCALES.iter().rev().find(|s| n >= s.3).unwrap_or(&SCALES[0]);
    let hi = n / base;
    let lo = n % base;
    let w = format!("{} {}", ru_number_to_words(hi), plural(hi, one, few, many));
    if lo == 0 { w } else { format!("{} {}", w, ru_number_to_words(lo)) }
}

// ------------------------------------------------------------------
//  G2P core (alphabet verified against the voice assets, see above)
// ------------------------------------------------------------------
/// Palatalized consonants + й.
fn is_soft_sym(p: &str) -> bool {
    p.len() == 1 && SOFT_CONS.contains(p)
}

fn is_voiced_obstruent(p: &str) -> bool {
    p.len() == 1 && VOICED_OBS.contains(p)
}

fn is_voiceless_obstruent(p: &str) -> bool {
    p.len() == 1 && VOICELESS_OBS.contains(p)
}

fn devoice(p: &str) -> &'static str {
    match p {
        "b" => "p", "B" => "P", "g" => "k", "G" => "K", "d" => "t", "D" => "T",
        "v" => "f", "V" => "F", "z" => "s", "w" => "C", "Z" => "S", "h" => "x",
        _ => "",
    }
}

fn voice(p: &str) -> &'static str {
    match p {
        "p" => "b", "P" => "B", "k" => "g", "K" => "G", "t" => "d", "T" => "D",
        "f" => "v", "F" => "V", "s" => "z", "C" => "w", "S" => "Z",
        _ => "",
    }
}

fn is_ru_vowel(c: char) -> bool {
    matches!(c, 'а' | 'е' | 'ё' | 'и' | 'о' | 'у' | 'ы' | 'э' | 'ю' | 'я')
}

/// Vowel letters whose consonant is pronounced soft (or which carry a /j/ onset).
fn is_iotated(c: char) -> bool {
    matches!(c, 'е' | 'ё' | 'ю' | 'я')
}

/// Monosyllabic function words that lose their stress to a neighbouring word.
fn is_ru_clitic(w: &str) -> bool {
    matches!(
        w,
        "в" | "с" | "к" | "и" | "а" | "у" | "о" | "на" | "по" | "за" | "до" | "от" | "из" | "об" | "под" | "над"
            | "про" | "не" | "ни" | "но" | "же" | "бы" | "ли" | "то" | "ко" | "во" | "со" | "изо" | "обо"
    )
}

/// Strips explicit stress marks (`+` before a vowel, U+0301 / U+00B4 after it) and
/// lowercases. Returns (letters, index of the explicitly stressed vowel if any).
fn clean_word(raw: &str) -> (Vec<char>, Option<usize>) {
    let mut chars: Vec<char> = Vec::new();
    let mut stress: Option<usize> = None;
    let mut nvow = 0usize;
    let mut pending = false;
    for ch in raw.chars() {
        match ch {
            '+' | '\u{0301}' | '\u{00B4}' | '`' => {
                // mark after a vowel -> that vowel; otherwise the next one
                if matches!(ch, '+' | '`') && chars.last().map(|&c| is_ru_vowel(c)) != Some(true) {
                    pending = true;
                } else if stress.is_none() {
                    stress = Some(nvow.saturating_sub(1));
                }
            }
            _ => {
                let lo = ch.to_lowercase().next().unwrap_or(ch);
                if !('\u{0400}'..='\u{04FF}').contains(&lo) {
                    continue;
                }
                if is_ru_vowel(lo) {
                    if pending && stress.is_none() {
                        stress = Some(nvow);
                    }
                    pending = false;
                    nvow += 1;
                }
                chars.push(lo);
            }
        }
    }
    if nvow == 0 {
        stress = None;
    }
    (chars, stress)
}

/// Words whose Apple pronunciation was measured against Apple's own audio and is not
/// what the letter-to-sound rules give.  Kept sorted (byte order) for binary search.  The
/// words in which е is said as э are not here: `assets/hard-e-ru.txt` has them, and the
/// rules read them right.
static RU_LEXICON: &[(&str, &str)] = &[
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
    ("токио", "t o K $ o"), // То́кио with a full last о, as it is meant; Apple's voice reduces it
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
];

fn ru_lexicon_lookup(word: &str) -> Option<&'static str> {
    RU_LEXICON
        .binary_search_by(|(w, _)| (*w).cmp(word))
        .ok()
        .map(|i| RU_LEXICON[i].1)
}

/// Words whose pronunciation cannot be derived by rule (Siri symbols).
fn ru_irregular(word: &str) -> Option<&'static str> {
    Some(match word {
        "что" => "S t o",
        "чтобы" => "S t o b I",
        "чтоб" => "S t o p",
        "конечно" => "k ^ N e S n @",
        "скучно" => "C k U S n @",
        "нарочно" => "n @ r o S n @",
        "сегодня" => "C $ v o d N ^",
        "сейчас" => "C $ Q A s", // the й is not pronounced
        "здравствуйте" => "z d r A s t v J j T I",
        "здравствуй" => "z d r A s t v J j",
        // the уй is not pronounced, and the л stays hard: measured against Apple's own audio
        // (the soft L was 7 units farther), the same as RU_LEXICON has it
        "пожалуйста" => "p ^ Z a l s t @",
        "английский" => "^ n g L i s K $ j", // no й before с
        "английские" => "^ n g L i j s K i j",
        "английское" => "^ n g L i j s k o j",
        // long consonants that the spelling does not show consistently
        "программа" => "p r ^ g r a m m @",
        "программе" => "p r ^ g r a M M $",
        "программу" => "p r ^ g r a m m J",
        "программы" => "p r ^ g r a m m I",
        "грамматика" => "g r @ m m a T $ k @",
        "долларе" => "d o l l @ R $",
        "доллары" => "d o l l @ r I",
        "иллюстрация" => "$ L L Y s t r a c I j",
        "коллеги" => "k ^ L L e G $",
        "миллисекунду" => "M $ L L $ s $ k u n d J",
        // numbers and other words with a consonant dropped or merged
        "одиннадцать" => "^ D i n ^ c a T",
        "шестьдесят" => "S E C D D $ C A t",
        "приветствую" => "p R $ V e c t v J Y",
        "приветствуем" => "p R $ V e c t v J j m",
        "съешь" => "s j e S",
        "вверх" => "f V e r x",
        "моего" => "m @ j v o",
        // forms of русский / Россия and of Apple as Apple's lexicon has them
        "русский" => "r u s K $ j",
        "русские" => "r u s s K j",
        "русская" => "r u s K @ j @",
        "русском" => "r u s s K @ m",
        "россия" => "r ^ s i j",
        "россии" => "r ^ s i $",
        "эппл" => "E p p l",
        "эппла" => "E p p l @",
        "эпплу" => "E p p l J",
        "солнце" => "s o n c y",
        "сердце" => "C e r c y",
        "чувство" => "Q U s t v @",
        "бог" => "b o x",
        "счёт" => "W O t",
        "яхта" => "j a x t @",
        _ => return None,
    })
}

/// Orthographic simplifications applied before letter-to-sound conversion.  Only the -ние
/// rule removes a vowel, and it never touches a word whose last two vowels carry the stress.
fn apply_ru_ortho(chars: &mut Vec<char>, stress_vi: Option<usize>) {
    fn replace_all(chars: &mut Vec<char>, from: &[char], to: &[char]) {
        let mut i = 0;
        while i + from.len() <= chars.len() {
            if chars[i..i + from.len()] == *from {
                chars.splice(i..i + from.len(), to.iter().copied());
            }
            i += 1;
        }
    }
    let n = chars.len();
    // plural verb ending -ете after a vowel keeps its middle vowel and drops the final one
    // (делаете -> "D e l @ j $ T"), unlike -ет (делает -> "D e l @ j t")
    if n >= 5 {
        let nv = chars.iter().filter(|&&c| is_ru_vowel(c)).count();
        if chars[n - 3..n] == ['е', 'т', 'е'] && is_ru_vowel(chars[n - 4]) && stress_vi != Some(nv - 1) {
            chars.splice(n - 3..n, ['ь', 'е', 'т', 'ь']); // "ете" -> "ьеть"
        }
    }
    // verbal nouns in -ние: the и is not pronounced (чтение -> "Q T e N j @", объявление)
    if n >= 4 {
        let nv = chars.iter().filter(|&&c| is_ru_vowel(c)).count();
        let last_two_unstressed = stress_vi.map_or(true, |s| s + 2 < nv);
        if chars[n - 3..n] == ['н', 'и', 'е'] && is_ru_vowel(chars[n - 4]) && last_two_unstressed {
            chars[n - 2] = 'ь'; // "ние" -> "нье"
        }
    }
    // unstressed -ого / -его (genitive / adjective endings) is pronounced -ово / -ево
    if n >= 4 {
        let tail: Vec<char> = chars[n - 3..].to_vec();
        let stem: String = chars[..n - 3].iter().collect();
        // много and its compounds keep [g]
        if (tail == ['о', 'г', 'о'] || tail == ['е', 'г', 'о']) && !stem.ends_with("мн") {
            chars[n - 2] = 'в';
        }
    }
    // -ться / -тся -> -ца
    let k = chars.len();
    if k >= 4 {
        if chars[k - 4..k] == ['т', 'ь', 'с', 'я'] {
            chars.splice(k - 4..k, ['ц', 'а']);
        } else if chars[k - 3..k] == ['т', 'с', 'я'] {
            chars.splice(k - 3..k, ['ц', 'а']);
        }
    }
    // silent-consonant clusters
    replace_all(chars, &['с', 'т', 'н'], &['с', 'н']);
    replace_all(chars, &['з', 'д', 'н'], &['з', 'н']);
    replace_all(chars, &['с', 'т', 'л'], &['с', 'л']);
    replace_all(chars, &['в', 'с', 'т', 'в'], &['с', 'т', 'в']);
    replace_all(chars, &['н', 'т', 'с', 'т', 'в'], &['н', 'с', 'т', 'в']); // агентство
    replace_all(chars, &['з', 'с', 'к'], &['с', 'к']); // французский, узбекский
    replace_all(chars, &['л', 'н', 'ц'], &['н', 'ц']);
    replace_all(chars, &['р', 'д', 'ц'], &['р', 'ц']);
    replace_all(chars, &['н', 'д', 'с', 'к'], &['н', 'с', 'к']);
    replace_all(chars, &['н', 'т', 'с', 'к'], &['н', 'с', 'к']);
    // assimilated affricates / fricatives
    replace_all(chars, &['с', 'ч'], &['щ']);
    replace_all(chars, &['з', 'ч'], &['щ']);
    replace_all(chars, &['т', 'ч'], &['ч']);
    replace_all(chars, &['д', 'ч'], &['ч']);
    replace_all(chars, &['т', 'ц'], &['ц']);
    replace_all(chars, &['д', 'ц'], &['ц']);
}

/// Index (0-based, among vowels) of the stressed vowel: explicit marks, ё, clitic
/// detection, then `stress-ru-overrides.txt` and `stress-ru.txt`; suffix rules only for
/// a word neither has.  `None` for an unstressed clitic.
fn ru_stress_index(chars: &[char], explicit: Option<usize>, word: &str) -> Option<usize> {
    let vpos: Vec<usize> = chars.iter().enumerate().filter(|(_, &c)| is_ru_vowel(c)).map(|(i, _)| i).collect();
    let nv = vpos.len();
    if nv == 0 {
        return None;
    }
    if let Some(e) = explicit {
        return Some(e.min(nv - 1));
    }
    // The overrides are the user's word, and come before ё: ё carries the stress in all but
    // a few words (трёхэта́жный), and that is where those are put
    if let Some((i, _)) = super::stress_dict::lookup_override(word) {
        return Some(i.min(nv - 1));
    }
    if let Some(yo) = vpos.iter().position(|&p| chars[p] == 'ё') {
        return Some(yo);
    }
    if nv == 1 && is_ru_clitic(word) {
        return None; // unstressed clitic: reduce relative to the following word
    }
    if nv == 1 {
        return Some(0);
    }
    // The overrides of the generated dictionary decide first, then the dictionary.  It
    // holds one reading for a word whose stress depends on context, and that reading is
    // used unless the overrides give another.
    if let Some((i, _)) = super::stress_dict::lookup(word) {
        return Some(i.min(nv - 1));
    }
    // a word written with э for its е (модэль, as the voice says it) has the stress of
    // its spelling
    if word.contains('э') {
        let spelled = word.replace('э', "е");
        if let Some((i, _)) = super::stress_dict::lookup(&spelled) {
            return Some(i.min(nv - 1));
        }
    }
    Some(guess_ru_stress(word, nv))
}

/// Context of one vowel letter inside a word.
struct VowelCtx<'a> {
    prev_cons: Option<&'a str>, // last consonant symbol emitted before this vowel
    glide: bool,                // word-initial, or after a vowel / ь / ъ: needs a /j/ onset
    word_initial: bool,
    after_vowel: bool,          // the previous letter is a vowel
    after_yerik: bool,          // the previous letter is ь / ъ
    stressed: bool,
    pretonic: bool,             // the stressed vowel comes directly after this one
    final_vowel: bool,
}

/// Picks the Siri phoneme symbol(s) for a Russian vowel letter (see the alphabet table
/// at the top of this module).  The rules were derived by matching Apple's own audio.
///
/// Stressed vowels keep their full quality; a soft consonant in front selects the
/// palatal-coloured variant (а -> A, у -> U).  Unstressed vowels are reduced:
///   о/а  -> "^" right before the stress, "@" elsewhere
///   е/и  -> "$" after a soft consonant; "I" after ж / ш / ц, or word-initially right
///           before the stress (извините, имя)
///   я    -> "y" after a soft consonant, "$" after a hard one, "I" word-finally
///   ы    -> "I"
///   у/ю  -> "J" after a hard consonant, "Y" after a soft one
fn ru_vowel_syms(c: char, ctx: &VowelCtx) -> Vec<&'static str> {
    let soft = ctx.prev_cons.map(is_soft_sym).unwrap_or(false);
    let after_zhs = matches!(ctx.prev_cons, Some("Z" | "S")); // always-hard ж / ш
    let after_ts = ctx.prev_cons == Some("c"); // always-hard ц
    let reduced_a = if ctx.pretonic { "^" } else { "@" };
    let mut out: Vec<&'static str> = Vec::new();
    let sym: &'static str = match c {
        // о after ь / л keeps its /j/ onset (батальон -> "L j o n", каньон -> "N j o n")
        'о' if ctx.after_yerik => {
            out.push("j");
            if ctx.stressed { "o" } else { "@" }
        }
        // а / о: full when stressed; directly before the stress "^", elsewhere "@"
        'а' | 'о' if ctx.stressed => match c {
            'а' if soft => "A",
            'а' => "a",
            _ => "o",
        },
        'а' | 'о' => reduced_a,
        'я' if ctx.glide => {
            out.push("j");
            if ctx.stressed {
                "A"
            } else if ctx.pretonic {
                "$"
            } else {
                "@"
            }
        }
        'я' => {
            if ctx.stressed {
                "A"
            } else if ctx.final_vowel {
                // неделя -> "L I", but время / имя end in "M @"
                if ctx.prev_cons == Some("M") {
                    "@"
                } else {
                    "I"
                }
            } else if soft {
                "y" // рябина -> "R y B i n @"
            } else {
                "$" // месяц -> "M e C $ c"
            }
        }
        'ё' => {
            if ctx.glide {
                out.push("j");
            }
            "O"
        }
        'э' => {
            if ctx.stressed {
                "E"
            } else {
                "I"
            }
        }
        // after the always-hard ж / ш / ц: е -> E / I, и -> y (ж, ш) or i (ц) / I
        'е' | 'и' if after_zhs || after_ts => match (c, ctx.stressed) {
            ('е', true) => "E",
            ('и', true) if after_zhs => "y", // шина -> "S y n @"
            ('и', true) => "i", // цирк -> "c i r k"
            _ => "I", // должен -> "d o l Z I n", станция -> "s t a N c I j"
        },
        'е' => {
            if ctx.glide {
                out.push("j");
                if ctx.stressed {
                    "e"
                } else {
                    "$"
                }
            } else if ctx.stressed {
                "e"
            } else {
                "$"
            }
        }
        'и' => {
            if ctx.after_yerik {
                out.push("j"); // семьи -> "C e M j i", третьи -> "t R e T j $"
            }
            if ctx.stressed {
                "i"
            } else if ctx.word_initial && ctx.pretonic {
                "I" // имя -> "I M @", извините -> "I z V $ N i T $"
            } else {
                "$"
            }
        }
        'ы' => {
            if ctx.stressed {
                "y"
            } else {
                "I"
            }
        }
        'у' => {
            if ctx.stressed {
                // after a soft consonant (люди, ключ) "U", after a hard one (утро,
                // русский, могу) "u"
                if soft {
                    "U"
                } else {
                    "u"
                }
            } else if soft {
                "Y"
            } else {
                "J"
            }
        }
        'ю' => {
            // word-final unstressed ю after a vowel carries no /j/ (чаю -> Q A Y), but keeps it
            // after ь (дверью -> "d V e R j Y")
            if ctx.glide && !(ctx.final_vowel && !ctx.stressed && ctx.after_vowel) {
                out.push("j");
            }
            if ctx.stressed {
                "U"
            } else {
                "Y"
            }
        }
        _ => "@",
    };
    out.push(sym);
    out
}

/// Whether the consonant letter at `i` is pronounced palatalized: before ь or a soft
/// vowel always; т/д/с/з/н additionally take the softness of a following soft dental
/// consonant or ч/щ (идти, жизнь, женщина, пончик).
fn cons_is_soft(chars: &[char], i: usize) -> bool {
    match chars[i] {
        'ч' | 'щ' | 'й' => true,
        'ж' | 'ш' | 'ц' => false,
        _ => {
            let mut j = i + 1;
            while j < chars.len() && chars[j] == chars[i] {
                j += 1; // doubled consonant letter: look past the twin
            }
            match chars.get(j) {
                Some('ь') => true,
                Some(c) if is_iotated(*c) || *c == 'и' => true,
                Some(c) if is_ru_vowel(*c) => false,
                Some(c) => {
                    // assimilative softness: т / д / с / з / н soften before a soft
                    // dental or before ч / щ (идти, жизнь, женщина, пончик), but not
                    // before soft labials or velars (ответ, тонкий)
                    matches!(chars[i], 'т' | 'д' | 'с' | 'з' | 'н')
                        && matches!(*c, 'т' | 'д' | 'с' | 'з' | 'н' | 'ч' | 'щ')
                        && cons_is_soft(chars, j)
                }
                None => false,
            }
        }
    }
}

fn hard_sym(c: char) -> &'static str {
    match c {
        'п' => "p", 'б' => "b", 'т' => "t", 'д' => "d", 'к' => "k", 'г' => "g",
        'ф' => "f", 'в' => "v", 'с' => "s", 'з' => "z", 'х' => "x", 'м' => "m",
        'н' => "n", 'л' => "l", 'р' => "r", 'ж' => "Z", 'ш' => "S", 'ц' => "c",
        'ч' => "Q", 'щ' => "W", 'й' => "j",
        _ => "",
    }
}

fn soft_sym(c: char) -> &'static str {
    match c {
        'п' => "P", 'б' => "B", 'т' => "T", 'д' => "D", 'к' => "K", 'г' => "G",
        'ф' => "F", 'в' => "V", 'с' => "C", 'з' => "w", 'х' => "X", 'м' => "M",
        'н' => "N", 'л' => "L", 'р' => "R",
        _ => "",
    }
}

/// Converts one Russian word into Siri ru-RU phoneme symbols.
/// `next_stressed_first` tells whether the following word carries its stress on the
/// first syllable; it drives vowel reduction of unstressed clitics (на, не, и ...).
fn word_to_ru_phones(raw: &str, next_stressed_first: Option<bool>) -> Vec<&'static str> {
    let (chars, explicit) = clean_word(raw);
    if chars.is_empty() {
        return Vec::new();
    }
    let word: String = chars.iter().collect();
    // The е an LLM wrote where the voice says ё (надежный -> надёжный, все stays все):
    // `assets/e-to-yo-ru-overrides.txt` keeps its exceptions and the stress dictionary
    // tells the rest.  Before the irregulars and the measured table: they are keyed by the
    // corrected spelling (счёт, вошёл).  The е and the ё sit in the same vowel slot, so
    // `chars` is rebuilt from the corrected word and the stress index is unchanged.
    let word = match super::e_to_yo::fix(&word) {
        Cow::Borrowed(_) => word,
        Cow::Owned(said) => said,
    };
    let chars: Vec<char> = word.chars().collect();
    if let Some(sp) = ru_irregular(&word) {
        return sp.split_whitespace().collect();
    }
    // The е the voice says as э (`assets/hard-e-ru.txt`), before the rules and before the
    // measured table: that table was filled without the list.
    let hard_e = super::hard_e::positions(&word);
    // a measured pronunciation wins over the rules, unless the caller marked the stress
    if explicit.is_none() && hard_e.is_empty() {
        if let Some(sp) = ru_lexicon_lookup(&word) {
            return sp.split_whitespace().collect();
        }
    }
    let stress_vi = ru_stress_index(&chars, explicit, &word);

    // Every such е becomes э, and the rules do the rest: the consonant before it is not
    // softened (модэль -> "m ^ d E L", сэксуально -> "s I k s J a L n @")
    let mut chars = chars;
    for &i in &hard_e {
        chars[i] = 'э';
    }
    apply_ru_ortho(&mut chars, stress_vi);
    if chars.is_empty() {
        return Vec::new();
    }

    let mut phones: Vec<&'static str> = Vec::new();
    let mut seen_vowels = 0usize;
    let mut prev_cons: Option<&'static str> = None;
    let n = chars.len();
    let n_vowels = chars.iter().filter(|&&c| is_ru_vowel(c)).count();
    let mut i = 0;
    while i < n {
        let c = chars[i];
        if c == 'ь' || c == 'ъ' {
            i += 1;
            continue;
        }
        if is_ru_vowel(c) {
            let final_vowel = i + 1 == n;
            let after_vowel = i > 0 && is_ru_vowel(chars[i - 1]);
            let after_j = i > 0 && chars[i - 1] == 'й';
            let after_yerik = i > 0 && matches!(chars[i - 1], 'ь' | 'ъ');
            let stressed = match stress_vi {
                Some(sv) => seen_vowels == sv,
                None => next_stressed_first.is_none(),
            };
            // An unstressed е / я / ю right behind another vowel keeps only its /j/ when more
            // letters follow (делает -> "j t", моего -> "j v o", знают -> "j t").  Word-finally
            // there is no /j/ at all: е / я become a plain reduced "I" (большое -> "o I",
            // новая -> "@ I") and ю becomes "Y" (чаю -> "Q A Y").
            let final_reduced = !stressed && final_vowel && matches!(c, 'е' | 'я') && (after_vowel || after_j);
            let elided = !stressed && !final_vowel && after_vowel && matches!(c, 'е' | 'я' | 'ю');
            let glide = i == 0 || after_vowel || after_yerik;
            let ctx = VowelCtx {
                prev_cons,
                glide,
                word_initial: i == 0,
                after_vowel,
                after_yerik,
                stressed,
                // the preposition о is "^" wherever the stress of the next word falls
                // (о погоде, о заре), as Apple's voice says it
                pretonic: word == "о"
                    || match stress_vi {
                        Some(sv) => seen_vowels + 1 == sv,
                        None => next_stressed_first == Some(true),
                    },
                final_vowel,
            };
            seen_vowels += 1;
            if final_reduced {
                phones.push("I");
                prev_cons = None;
                i += 1;
                continue;
            }
            if elided {
                phones.push("j");
                prev_cons = None;
                i += 1;
                continue;
            }
            phones.extend(ru_vowel_syms(c, &ctx));
            prev_cons = None;
            i += 1;
            continue;
        }
        // consonant
        // the й of -ое / -ые / -ие is silent before a word-final unstressed е
        if c == 'й' && matches!(chars.get(i + 1), Some('е')) && i + 2 == n && stress_vi != Some(n_vowels - 1) {
            i += 1;
            continue;
        }
        // doubled consonant letters: a long с/з/ш/ж/н/р keeps two phones (класс, терраса,
        // ванна, жужжит); the others collapse to one (пицца, аллея, грамматика)
        if matches!(chars.get(i + 1), Some(&nc) if nc == c)
            && !(matches!(c, 'ж' | 'ш' | 'з' | 'с' | 'н' | 'р')
                && !(c == 'с' && chars.get(i + 2) == Some(&'к')))
        {
            // ... but сс before к stays single (русский, французский)
            i += 1; // collapse doubled consonant letters
            continue;
        }
        let sym = if matches!(c, 'ч' | 'щ' | 'й') {
            hard_sym(c)
        } else if cons_is_soft(&chars, i) {
            soft_sym(c)
        } else {
            hard_sym(c)
        };
        if !sym.is_empty() {
            phones.push(sym);
            prev_cons = Some(sym);
        }
        i += 1;
    }

    // г -> х before к / ч (мягкий, легко, легче)
    for idx in 0..phones.len() {
        if matches!(phones[idx], "g" | "G") && matches!(phones.get(idx + 1), Some(&("k" | "K" | "Q" | "W"))) {
            phones[idx] = "x";
        }
    }
    // regressive voicing assimilation between adjacent obstruents
    let m = phones.len();
    for idx in (0..m.saturating_sub(1)).rev() {
        let cur = phones[idx];
        let right = phones[idx + 1];
        if is_voiced_obstruent(cur) && is_voiceless_obstruent(right) {
            phones[idx] = devoice(cur);
        } else if is_voiceless_obstruent(cur)
            && is_voiced_obstruent(right)
            && !matches!(right, "v" | "V" | "h")
        {
            let v = voice(cur);
            if !v.is_empty() {
                phones[idx] = v;
            }
        }
    }
    // word-final devoicing of obstruents (and any voiced cluster before them)
    for idx in (0..m).rev() {
        let cur = phones[idx];
        if is_voiced_obstruent(cur) {
            phones[idx] = devoice(cur);
        } else if !is_voiceless_obstruent(cur) {
            break;
        }
    }
    phones
}

fn guess_ru_stress(word: &str, num_v: usize) -> usize {
    // Common suffixes with predictable Russian stress
    if word.ends_with("ировать") || word.ends_with("изировать") {
        return num_v.saturating_sub(4);
    }
    if word.ends_with("овать") || word.ends_with("евать") || word.ends_with("ировать") {
        return num_v.saturating_sub(3);
    }
    if word.ends_with("ение") || word.ends_with("ание") || word.ends_with("яние") || word.ends_with("анный")
        || word.ends_with("янный") || word.ends_with("енный") || word.ends_with("ующей") || word.ends_with("ующий")
    {
        return num_v.saturating_sub(3);
    }
    if word.ends_with("ция") || word.ends_with("ние") || word.ends_with("тие") || word.ends_with("ость")
        || word.ends_with("ский") || word.ends_with("ская") || word.ends_with("ское") || word.ends_with("ские")
        || word.ends_with("ить") || word.ends_with("ать") || word.ends_with("ять") || word.ends_with("еть")
        || word.ends_with("ый") || word.ends_with("ий") || word.ends_with("ая") || word.ends_with("ое")
    {
        return num_v.saturating_sub(2);
    }
    num_v.saturating_sub(2)
}
