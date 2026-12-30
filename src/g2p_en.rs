//! English words inside Russian text: the phonemes of one English word, in Apple's Nashville Alphabet.

// ============================================================================
// English words inside Russian text: the phonemes of one English word, in Apple's
// Nashville Alphabet (verified against
// SiriTTS.framework/Resources/PhoneticAlphabet/en-US_nashville)
//
// A word in Latin letters inside Russian text is said in English with a Russian
// accent: `g2p_ru` asks this front-end for the word's phonemes and writes them in
// Russian letters.  Only single words are pronounced here; Russian text is never
// chunked or normalized by English rules.
// ============================================================================

use std::collections::HashMap;

/// Phonemes of one English word, for voices of other languages saying it.
pub fn latin_word_phones(word: &str) -> Vec<String> {
    let all_caps = word.len() >= 2 && word.len() <= 5 && word.chars().all(|c| c.is_ascii_uppercase());
    // Inside another language, a short word in capitals is an acronym and its letters are
    // named (USB, HDMI, LED), the few that are words even there excepted.  Capitals with
    // five letters are more often an ordinary word written in capitals (HELLO, WORLD), when
    // English running text knows it.
    let lex = build_lexicon();
    let spelled = all_caps
        && !matches!(word, "NASA" | "NATO" | "UNESCO" | "WIFI")
        && !(word.len() == 5 && lex.contains_key(word.to_ascii_lowercase().as_str()));
    if spelled {
        return spelled_letters(word);
    }
    word_to_nashville(word, &lex)
}

/// Converts one English word into Apple Nashville phonemes.
fn word_to_nashville(raw: &str, lex: &HashMap<&'static str, &'static str>) -> Vec<String> {
    let lower = raw.to_ascii_lowercase();

    // Direct lexicon lookup
    if let Some(&ph) = lex.get(lower.as_str()) {
        return apply_nashville_allophones(ph.split_whitespace().map(|s| s.to_string()).collect());
    }

    // All-caps short acronyms (e.g. "API", "TTS", "CPU", "WAV", "SQL") -> spell letters
    if raw.len() >= 2 && raw.len() <= 5 && raw.chars().all(|c| c.is_ascii_uppercase()) {
        // Unless it's a pronounceable acronym like NASA/WAVE/RUST
        let has_vowel = raw.chars().any(|c| matches!(c, 'A' | 'E' | 'I' | 'O' | 'U'));
        if !has_vowel || matches!(raw, "API" | "CLI" | "GUI" | "URL" | "URI" | "IOS" | "SDK" | "MIL" | "RNN" | "GRU" | "PCM" | "WAV" | "AI") {
            return spelled_letters(raw);
        }
    }

    // Morphological inflection fallback (possessive 's, plurals -s/-es, past -ed, -ing, -ly)
    if let Some(stem) = lower.strip_suffix("'s") {
        if let Some(&ph) = lex.get(stem) {
            let mut v: Vec<String> = ph.split_whitespace().map(|s| s.to_string()).collect();
            append_s_suffix(&mut v);
            return apply_nashville_allophones(v);
        }
    }
    if lower.len() > 4 {
        if let Some(stem) = lower.strip_suffix("ing") {
            if let Some(&ph) = lex.get(stem).or_else(|| {
                let e_stem = format!("{}e", stem);
                lex.get(e_stem.as_str())
            }) {
                let mut v: Vec<String> = ph.split_whitespace().map(|s| s.to_string()).collect();
                v.push("I".into());
                v.push("N".into());
                return apply_nashville_allophones(v);
            }
        }
        if let Some(stem) = lower.strip_suffix("ed") {
            if let Some(&ph) = lex.get(stem).or_else(|| {
                let e_stem = format!("{}e", stem);
                lex.get(e_stem.as_str())
            }) {
                let mut v: Vec<String> = ph.split_whitespace().map(|s| s.to_string()).collect();
                append_ed_suffix(&mut v);
                return apply_nashville_allophones(v);
            }
        }
        if let Some(stem) = lower.strip_suffix("ly") {
            if let Some(&ph) = lex.get(stem) {
                let mut v: Vec<String> = ph.split_whitespace().map(|s| s.to_string()).collect();
                v.push("l".into());
                v.push("i".into());
                return apply_nashville_allophones(v);
            }
        }
        if let Some(stem) = lower.strip_suffix("es") {
            if let Some(&ph) = lex.get(stem) {
                let mut v: Vec<String> = ph.split_whitespace().map(|s| s.to_string()).collect();
                append_s_suffix(&mut v);
                return apply_nashville_allophones(v);
            }
        }
        if let Some(stem) = lower.strip_suffix('s') {
            if let Some(&ph) = lex.get(stem) {
                let mut v: Vec<String> = ph.split_whitespace().map(|s| s.to_string()).collect();
                append_s_suffix(&mut v);
                return apply_nashville_allophones(v);
            }
        }
    }

    // Rule-based English Letter-to-Sound (LTS) engine
    let raw_phones = english_lts(&lower);
    apply_nashville_allophones(raw_phones)
}

/// An acronym read letter by letter: "USB" -> the names of U, S and B.
fn spelled_letters(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    for ch in raw.chars() {
        let letter = match ch {
            'A' => "J:", 'B' => "b i:", 'C' => "s i:", 'D' => "d i:",
            'E' => "i:", 'F' => "E: f", 'G' => "G i:", 'H' => "J: C",
            'I' => "Y:", 'J' => "G J:", 'K' => "K J:", 'L' => "E: l",
            'M' => "E: m", 'N' => "E: n", 'O' => "O:", 'P' => "P i:",
            'Q' => "K j u:", 'R' => "a: r", 'S' => "E: s", 'T' => "146 i:",
            'U' => "j u:", 'V' => "v i:", 'W' => "d ^: b L j u",
            'X' => "E: k s", 'Y' => "w Y:", 'Z' => "z i:",
            _ => "",
        };
        out.extend(letter.split_whitespace().map(|s| s.to_string()));
    }
    out
}

fn append_s_suffix(v: &mut Vec<String>) {
    match v.last().map(|s| s.as_str()) {
        Some("s" | "z" | "S" | "Z" | "C" | "G") => {
            v.push("I".into());
            v.push("z".into());
        }
        Some("p" | "P" | "t" | "146" | "k" | "K" | "f" | "T") => v.push("s".into()),
        _ => v.push("z".into()),
    }
}

fn append_ed_suffix(v: &mut Vec<String>) {
    match v.last().map(|s| s.as_str()) {
        Some("t" | "146" | "d") => {
            v.push("I".into());
            v.push("d".into());
        }
        Some("p" | "P" | "k" | "K" | "f" | "s" | "S" | "C" | "T") => v.push("t".into()),
        _ => v.push("d".into()),
    }
}

fn is_vowel_sym(s: &str) -> bool {
    let base = s.trim_end_matches(':');
    matches!(
        base,
        "145" | "a" | "A" | "E" | "I" | "i" | "J" | "O" | "U" | "u" | "^" | "$" | "Y" | "@" | "y" | "e"
    )
}

fn is_stressed_vowel(s: &str) -> bool {
    s.ends_with(':') && is_vowel_sym(s)
}

/// Applies Apple's `g2p_lhp_rule.dat` allophone post-processing:
///   - Aspirates word-initial / stressed-onset stops: p->P, t->146, k->K (not after s)
///   - Ensures at least one primary-stressed vowel in content words
fn apply_nashville_allophones(mut phones: Vec<String>) -> Vec<String> {
    if phones.is_empty() {
        return phones;
    }
    // Aspirate initial p/t/k before vowel or r/l/w/j
    let n = phones.len();
    for i in 0..n {
        let after_s = i > 0 && phones[i - 1] == "s";
        let next_is_sonorant = i + 1 < n
            && (is_vowel_sym(&phones[i + 1])
                || matches!(phones[i + 1].as_str(), "r" | "l" | "w" | "j"));
        let stressed_ahead = (i + 1 < n && is_stressed_vowel(&phones[i + 1]))
            || (i + 2 < n
                && matches!(phones[i + 1].as_str(), "r" | "l" | "w" | "j")
                && is_stressed_vowel(&phones[i + 2]));

        if !after_s && (i == 0 || stressed_ahead) && next_is_sonorant {
            match phones[i].as_str() {
                "p" => phones[i] = "P".to_string(),
                "t" => phones[i] = "146".to_string(),
                "k" => phones[i] = "K".to_string(),
                _ => {}
            }
        }
    }
    phones
}

/// Rule-based English Letter-to-Sound engine producing Apple Nashville phonemes.
fn english_lts(word: &str) -> Vec<String> {
    let chars: Vec<char> = word.chars().filter(|c| c.is_ascii_alphabetic()).collect();
    let n = chars.len();
    if n == 0 {
        return vec![];
    }
    let mut out: Vec<String> = Vec::new();
    let is_v = |c: char| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y');
    let slice_eq = |idx: usize, pat: &str| -> bool {
        let pb: Vec<char> = pat.chars().collect();
        idx + pb.len() <= n && chars[idx..idx + pb.len()] == pb[..]
    };

    let mut i = 0;
    while i < n {
        // Common suffixes at end of word
        if i + 4 == n && slice_eq(i, "tion") {
            out.extend(["S", "$", "n"].iter().map(|&s| s.to_string()));
            i += 4;
            continue;
        }
        if i + 4 == n && slice_eq(i, "sion") {
            let prev_v = i > 0 && is_v(chars[i - 1]);
            out.extend([if prev_v { "Z" } else { "S" }, "$", "n"].iter().map(|&s| s.to_string()));
            i += 4;
            continue;
        }
        if i + 4 == n && slice_eq(i, "ture") {
            out.extend(["C", "e"].iter().map(|&s| s.to_string()));
            i += 4;
            continue;
        }
        if i + 4 == n && slice_eq(i, "able") {
            out.extend(["$", "b", "L"].iter().map(|&s| s.to_string()));
            i += 4;
            continue;
        }
        if i + 4 == n && slice_eq(i, "ible") {
            out.extend(["$", "b", "L"].iter().map(|&s| s.to_string()));
            i += 4;
            continue;
        }
        if i + 4 == n && slice_eq(i, "ment") {
            out.extend(["m", "$", "n", "t"].iter().map(|&s| s.to_string()));
            i += 4;
            continue;
        }
        if i + 4 == n && slice_eq(i, "ness") {
            out.extend(["n", "$", "s"].iter().map(|&s| s.to_string()));
            i += 4;
            continue;
        }
        if i + 3 == n && slice_eq(i, "ing") && i >= 2 {
            out.extend(["I", "N"].iter().map(|&s| s.to_string()));
            i += 3;
            continue;
        }
        if i + 3 == n && slice_eq(i, "ous") {
            out.extend(["$", "s"].iter().map(|&s| s.to_string()));
            i += 3;
            continue;
        }
        if i + 3 == n && slice_eq(i, "ful") {
            out.extend(["f", "U", "l"].iter().map(|&s| s.to_string()));
            i += 3;
            continue;
        }
        if i + 3 == n && slice_eq(i, "igh") {
            out.push("Y".into());
            i += 3;
            continue;
        }
        if slice_eq(i, "igh") {
            out.push("Y".into());
            i += 3;
            continue;
        }
        if slice_eq(i, "ough") {
            out.push("O".into());
            i += 4;
            continue;
        }
        if slice_eq(i, "tch") {
            out.push("C".into());
            i += 3;
            continue;
        }
        if slice_eq(i, "dge") {
            out.push("G".into());
            i += 3;
            continue;
        }
        if slice_eq(i, "sch") {
            out.extend(["s", "k"].iter().map(|&s| s.to_string()));
            i += 3;
            continue;
        }
        if slice_eq(i, "chr") {
            out.extend(["k", "r"].iter().map(|&s| s.to_string()));
            i += 3;
            continue;
        }
        // Consonant digraphs
        if slice_eq(i, "ch") {
            out.push("C".into());
            i += 2;
            continue;
        }
        if slice_eq(i, "sh") {
            out.push("S".into());
            i += 2;
            continue;
        }
        if slice_eq(i, "th") {
            // Voiced DH in function-word/intervocalic contexts, else TH
            let voiced = (i > 0 && i + 2 < n && is_v(chars[i - 1]) && is_v(chars[i + 2]))
                || (i + 3 == n && chars[i + 2] == 'e');
            out.push(if voiced { "D" } else { "T" }.into());
            i += 2;
            continue;
        }
        if slice_eq(i, "ph") {
            out.push("f".into());
            i += 2;
            continue;
        }
        if slice_eq(i, "wh") {
            out.push("w".into());
            i += 2;
            continue;
        }
        if slice_eq(i, "ng") {
            out.push("N".into());
            i += 2;
            continue;
        }
        if slice_eq(i, "nk") {
            out.extend(["N", "k"].iter().map(|&s| s.to_string()));
            i += 2;
            continue;
        }
        if slice_eq(i, "ck") {
            out.push("k".into());
            i += 2;
            continue;
        }
        if slice_eq(i, "qu") {
            out.extend(["k", "w"].iter().map(|&s| s.to_string()));
            i += 2;
            continue;
        }
        if i == 0 && (slice_eq(i, "kn") || slice_eq(i, "gn")) {
            out.push("n".into());
            i += 2;
            continue;
        }
        if i == 0 && slice_eq(i, "wr") {
            out.push("r".into());
            i += 2;
            continue;
        }
        if slice_eq(i, "gh") {
            // Silent gh after vowel
            if i == 0 {
                out.push("g".into());
            }
            i += 2;
            continue;
        }

        // Vowel teams & r-controlled vowels
        if slice_eq(i, "ee") || slice_eq(i, "ea") {
            out.push("i".into());
            i += 2;
            continue;
        }
        if slice_eq(i, "oo") {
            let short = i + 2 < n && matches!(chars[i + 2], 'k' | 'd' | 't');
            out.push(if short { "U" } else { "u" }.into());
            i += 2;
            continue;
        }
        if slice_eq(i, "ai") || slice_eq(i, "ay") {
            out.push("J".into());
            i += 2;
            continue;
        }
        if slice_eq(i, "oa") {
            out.push("O".into());
            i += 2;
            continue;
        }
        if slice_eq(i, "oi") || slice_eq(i, "oy") {
            out.push("y".into());
            i += 2;
            continue;
        }
        if slice_eq(i, "au") || slice_eq(i, "aw") {
            out.push("A".into());
            i += 2;
            continue;
        }
        if slice_eq(i, "ou") {
            out.push("@".into());
            i += 2;
            continue;
        }
        if slice_eq(i, "ow") {
            let end_o = i + 2 == n && n >= 4;
            out.push(if end_o { "O" } else { "@" }.into());
            i += 2;
            continue;
        }
        if slice_eq(i, "ew") || slice_eq(i, "ue") || slice_eq(i, "ui") {
            out.push("u".into());
            i += 2;
            continue;
        }
        if slice_eq(i, "ie") {
            out.push(if i + 2 == n && n <= 4 { "Y" } else { "i" }.into());
            i += 2;
            continue;
        }
        if slice_eq(i, "ei") || slice_eq(i, "ey") {
            out.push("J".into());
            i += 2;
            continue;
        }
        if slice_eq(i, "ar") && (i + 2 == n || !is_v(chars[i + 2])) {
            out.extend(["a", "r"].iter().map(|&s| s.to_string()));
            i += 2;
            continue;
        }
        if (slice_eq(i, "er") || slice_eq(i, "ir") || slice_eq(i, "ur"))
            && (i + 2 == n || !is_v(chars[i + 2]))
        {
            out.push("e".into());
            i += 2;
            continue;
        }
        if slice_eq(i, "or") && (i + 2 == n || !is_v(chars[i + 2])) {
            out.extend(["A", "r"].iter().map(|&s| s.to_string()));
            i += 2;
            continue;
        }

        // Silent final 'e' after consonant (e.g. "make", "time", "code")
        if i + 1 == n && chars[i] == 'e' && n >= 3 && !is_v(chars[i - 1]) {
            // Syllabic -le like "table", "apple"
            if chars[i - 1] == 'l' && n >= 4 && !is_v(chars[i - 2]) {
                if out.last().map(|s| s.as_str()) == Some("l") {
                    out.pop();
                }
                out.push("L".into());
            }
            i += 1;
            continue;
        }

        // Skip doubled consonants (ll, ss, tt, pp, nn, mm, rr, bb, dd, ff, gg, zz)
        if i + 1 < n && chars[i] == chars[i + 1] && !is_v(chars[i]) {
            i += 1;
            continue;
        }

        // Check CVCe (magic silent-e) lengthening
        let magic_e = i + 2 < n
            && !is_v(chars[i + 1])
            && chars[i + 2] == 'e'
            && (i + 3 == n || (i + 4 == n && matches!(chars[i + 3], 's' | 'd' | 'r')));

        match chars[i] {
            'a' => {
                if magic_e {
                    out.push("J".into());
                } else if i + 1 < n && chars[i + 1] == 'l' && (i + 2 == n || !is_v(chars[i + 2])) {
                    out.push("A".into());
                } else {
                    out.push("145".into());
                }
            }
            'e' => {
                if magic_e {
                    out.push("i".into());
                } else if i + 1 == n {
                    out.push("i".into());
                } else {
                    out.push("E".into());
                }
            }
            'i' => {
                out.push(if magic_e { "Y" } else { "I" }.into());
            }
            'o' => {
                if magic_e || (i + 1 == n) {
                    out.push("O".into());
                } else {
                    out.push("a".into());
                }
            }
            'u' => {
                if magic_e {
                    out.extend(["j", "u"].iter().map(|&s| s.to_string()));
                } else {
                    out.push("^".into());
                }
            }
            'y' => {
                if i == 0 {
                    out.push("j".into());
                } else if i + 1 == n {
                    out.push(if n <= 3 { "Y" } else { "i" }.into());
                } else {
                    out.push("I".into());
                }
            }
            'b' => {
                if !(i + 1 == n && i > 0 && chars[i - 1] == 'm') {
                    out.push("b".into());
                }
            }
            'c' => {
                let soft = i + 1 < n && matches!(chars[i + 1], 'e' | 'i' | 'y');
                out.push(if soft { "s" } else { "k" }.into());
            }
            'd' => out.push("d".into()),
            'f' => out.push("f".into()),
            'g' => {
                let soft = i + 1 < n && matches!(chars[i + 1], 'e' | 'i' | 'y') && i > 0;
                out.push(if soft { "G" } else { "g" }.into());
            }
            'h' => {
                if i == 0 || (i + 1 < n && is_v(chars[i + 1])) {
                    out.push("h".into());
                }
            }
            'j' => out.push("G".into()),
            'k' => out.push("k".into()),
            'l' => out.push("l".into()),
            'm' => out.push("m".into()),
            'n' => out.push("n".into()),
            'p' => out.push("p".into()),
            'q' => out.push("k".into()),
            'r' => out.push("r".into()),
            's' => {
                let z_end = i + 1 == n && i > 0 && is_v(chars[i - 1]);
                out.push(if z_end { "z" } else { "s" }.into());
            }
            't' => out.push("t".into()),
            'v' => out.push("v".into()),
            'w' => out.push("w".into()),
            'x' => {
                if i == 0 {
                    out.push("z".into());
                } else {
                    out.extend(["k", "s"].iter().map(|&s| s.to_string()));
                }
            }
            'z' => out.push("z".into()),
            _ => {}
        }
        i += 1;
    }

    // Assign primary stress ':' to the first non-schwa vowel
    let mut stressed = false;
    for p in &mut out {
        if is_vowel_sym(p) && p != "$" {
            p.push(':');
            stressed = true;
            break;
        }
    }
    if !stressed {
        for p in &mut out {
            if is_vowel_sym(p) {
                *p = "^:".to_string();
                break;
            }
        }
    }
    out
}

/// High-frequency & irregular English lexicon in Apple Nashville phonetic alphabet:
///   145={AE}, a={AA}, A={AO}, E={EH}, I={IH}, i={IY}, J={EY}, O={OW},
///   U={UH}, u={UW}, ^={AH}, $={AX/schwa}, Y={AY}, @={AW}, y={OY}, e={ER},
///   C={CH}, G={JH}, S={SH}, Z={ZH}, T={TH}, D={DH}, N={NG}, L={syllabic l},
///   164={syllabic n}, R={flap}, ':'=primary stress.
fn build_lexicon() -> HashMap<&'static str, &'static str> {
    let entries: &[(&str, &str)] = &[
        // Core greetings, pronouns, articles, prepositions, auxiliaries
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

        // Numbers & ordinals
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

        // Common tech, Apple, Siri, audio & programming words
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

        // Top ~350 common & irregular everyday English words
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

        // Common verbs (especially irregular ones!)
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
        ("without", "w I D @: t"), ("directly", "d e E: k t l i"),
        ("completely", "k $ m p l i: t l i"), ("automatically", "A R $ m 145: R I k l i"),
    ];
    entries.iter().copied().collect()
}
