//! е said as ё: text written by language models spells ё with е (надежный, пошел, поет,
//! трех), and the rules would read it as written.  This module asks the stress dictionary
//! which е is really a ё; the exceptions are the user's, in
//! `assets/e-to-yo-ru-overrides.txt`.

// ============================================================================
// е as ё
//
// Language models write ё as е everywhere: надежный, черный, пошел, поет, дешевый, трех.
// Read as written, that is надЕжный instead of надЁжный.  Whether an е is really a ё is
// not in the spelling, but it is in the stress dictionary: it holds the ё-reading of the
// word (надёжный) and usually the е-spelling beside it (надежный), written the way the
// models write it and with the same stress.  So a word with е, and no ё, is said with ё
//
//   at the one е whose ё-variant the dictionary has (надежный -> надёжный, ее -> её),
//   when the word itself is not in the dictionary, or carries its own stress on the same
//   vowel as the variant (поет = поёт, трехсот = трёхсот): then the е is only another way
//   to spell that ё.
//
// The е that stays unstressed in its own reading (поднесено, решено, села - сёла, текло,
// узнает) does not agree and stays as written - that е is how an unstressed ё is written,
// and a word whose readings differ in stress besides (берег - берёг) is another word.
// Words whose readings differ only in ё (все - всё, осел - осёл, вес - вёз, сел - сёл,
// ель - ёль) agree, so they are kept by the list below.  The list is
// `assets/e-to-yo-ru-overrides.txt`, yours to edit like the stress overrides and
// hard-e-ru.txt, and it decides before the rule:
//
//   все         written with е: this word form stays as written (все, вес, сел, осел, ель)
//   счёт        written with ё: this word form is said with its ё, however the rule reads
//               it (четвёртую, чёрных: the dictionary stresses their е-forms wrongly)
//   трёх-       a stem written with ё: every word that begins with it is said with its ё
//               (трехкомнатный -> трёхкомнатный), also where the dictionary has neither
//               spelling
//
// From `#` on a line is a comment.  Capitals are fine.  The rule needs the stress
// dictionary (`stress-ru.txt`); without it only the list decides.  What the voice itself
// does with the words written through е was measured against Apple's own `say`
// (`tools/apple_says_yo.py`): it says надёжный for надежный as well, and keeps все, осел
// and вес with their е.
// ============================================================================

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const FILE_NAME: &str = "e-to-yo-ru-overrides.txt";

fn is_ru_letter(c: char) -> bool {
    matches!(c, 'а'..='я' | 'ё')
}

/// The list: which words stay as written, which are said with their ё whatever the rule
/// says, and which stems do the same for every word that begins with them.
struct List {
    /// A word as written with е, and how it is said: `None` stays as written (все),
    /// `Some` is said with the ё of the entry (счёт).
    words: HashMap<String, Option<String>>,
    /// The stems, as written with е for matching and with ё for saying; longest first.
    stems: Vec<(String, String)>,
    entries: usize,
    path: PathBuf,
}

/// One line of the file: `(stem, the entry as written with е, how it is said)` - `None`
/// keeps the word as written, `Some` is the entry with its ё.
fn parse_entry(entry: &str) -> Result<(bool, String, Option<String>), String> {
    let lower: String = entry.chars().flat_map(char::to_lowercase).collect();
    let (stem, body) = match lower.strip_suffix('-') {
        Some(body) => (true, body),
        None => (false, lower.as_str()),
    };
    let chars: Vec<char> = body.chars().collect();
    if chars.is_empty() {
        return Err("there is nothing in front of the hyphen".to_string());
    }
    if let Some(c) = chars.iter().find(|&&c| !is_ru_letter(c)) {
        return Err(format!("'{}' is not a Russian letter (a stem ends in one hyphen)", c));
    }
    // the entry is written the way it is said: ё says ё, е keeps е
    let written: String = chars.iter().map(|&c| if c == 'ё' { 'е' } else { c }).collect();
    if chars.contains(&'ё') {
        Ok((stem, written, Some(body.to_string())))
    } else {
        if stem {
            return Err(
                "a stem has to be written with ё: a stem with е would catch the words it must leave alone"
                    .to_string(),
            );
        }
        if !written.contains('е') {
            return Err(
                "there is no е in it: a word is written with е to keep it as written, with ё to say it with ё"
                    .to_string(),
            );
        }
        Ok((false, written, None))
    }
}

fn parse(text: &str, path: &Path) -> Result<List, String> {
    let mut words: HashMap<String, Option<String>> = HashMap::new();
    let mut stems: Vec<(String, String)> = Vec::new();
    let mut entries = 0usize;
    for (n, line) in text.lines().enumerate() {
        let body = line.split('#').next().unwrap_or("").trim();
        if body.is_empty() {
            continue;
        }
        let mut fields = body.split_whitespace();
        let entry = fields.next().unwrap_or("");
        let bad = |what: &str| format!("{}: line {} ({}): {}", path.display(), n + 1, entry, what);
        if let Some(extra) = fields.next() {
            return Err(bad(&format!("one entry per line, and a comment starts with # ('{}' does not)", extra)));
        }
        let (stem, written, said) = parse_entry(entry).map_err(|what| bad(&what))?;
        entries += 1;
        if stem {
            match stems.iter_mut().find(|(s, _)| *s == written) {
                Some(old) => old.1 = said.unwrap_or_default(),
                None => stems.push((written, said.unwrap_or_default())),
            }
        } else {
            words.insert(written, said);
        }
    }
    stems.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    Ok(List { words, stems, entries, path: path.to_path_buf() })
}

impl List {
    /// How the word is said: `None` - the list does not have the word, `Some(None)` - as
    /// written, `Some(Some(ё))` - with the ё of the entry.
    fn word(&self, word: &str) -> Option<Option<&str>> {
        self.words.get(word).map(|said| said.as_deref())
    }

    /// The longest stem the word begins with, and how it is said: `(length in bytes of the
    /// stem as written, the stem with its ё)`.  A stem catches even the bare word itself
    /// (трёх- catches трех) and never a word it does not begin.
    fn stem(&self, word: &str) -> Option<(usize, &str)> {
        // the stems are as written with е, the word too; the longest first
        self.stems.iter().find(|(stem, _)| word.starts_with(stem.as_str())).map(|(stem, said)| (stem.len(), said.as_str()))
    }
}

static LIST: OnceLock<Option<List>> = OnceLock::new();

/// The word, said with ё where the list or the stress dictionary says so: надежный ->
/// надёжный, все stays все.  `word` is lower case, letters only.  A word without е, and a
/// word the list keeps, comes back unchanged.  The stress dictionary is asked only for a
/// word the list does not decide; without it (`stress-ru.txt`) only the list decides.
pub fn fix(word: &str) -> Cow<'_, str> {
    if !word.contains('е') {
        return Cow::Borrowed(word);
    }
    if let Some(list) = list() {
        match list.word(word) {
            Some(None) => return Cow::Borrowed(word),
            Some(Some(said)) => return Cow::Owned(said.to_string()),
            None => {}
        }
        if let Some((len, said)) = list.stem(word) {
            // the stem as it is said, and the rest of the word as it is written
            let mut out = String::with_capacity(word.len());
            out.push_str(said);
            out.push_str(&word[len..]);
            return Cow::Owned(out);
        }
    }
    // the rule: the one е whose ё-variant the dictionary has.  Where two е have a variant,
    // neither is forced (всеобъемлющий has one, железобетонный has none).
    let mut hit: Option<(usize, usize)> = None; // byte index of the е, stress of the variant
    let mut hits = 0usize;
    for (i, c) in word.char_indices() {
        if c != 'е' {
            continue;
        }
        let mut variant = String::with_capacity(word.len());
        variant.push_str(&word[..i]);
        variant.push('ё');
        variant.push_str(&word[i + c.len_utf8()..]);
        if let Some((stress, _)) = super::stress_dict::lookup(&variant) {
            hits += 1;
            if hits > 1 {
                return Cow::Borrowed(word);
            }
            hit = Some((i, stress));
        }
    }
    let (i, said_stress) = match hit {
        Some(hit) => hit,
        None => return Cow::Borrowed(word),
    };
    // The word's own reading, when the dictionary has it, has to carry its stress on the
    // same vowel as the variant (поет = поёт, трехсот = трёхсот): then the е is only
    // another way to spell that ё.  An е stressed elsewhere is how an unstressed ё is
    // written (поднесено, села - сёла), or the word is another word (берег - берёг), and
    // it stays as written.
    if let Some((own, _)) = super::stress_dict::lookup(word) {
        if own != said_stress {
            return Cow::Borrowed(word);
        }
    }
    let mut said = String::with_capacity(word.len());
    said.push_str(&word[..i]);
    said.push('ё');
    said.push_str(&word[i + 'е'.len_utf8()..]);
    Cow::Owned(said)
}

/// (path, number of entries) of the list, reading it first if necessary.  Unlike the
/// stress dictionary it has to be there, so a missing or malformed file is an error.
pub fn load() -> Result<(PathBuf, usize), String> {
    if let Some(list) = LIST.get().and_then(|l| l.as_ref()) {
        return Ok((list.path.clone(), list.entries));
    }
    let list = read()?;
    let info = (list.path.clone(), list.entries);
    let _ = LIST.set(Some(list));
    Ok(info)
}

/// The list, read without an error report when nobody asked for one at start-up.
fn list() -> Option<&'static List> {
    LIST.get_or_init(|| match read() {
        Ok(list) => Some(list),
        Err(e) => {
            eprintln!("Warning: ignoring the е as ё list, {}", e);
            None
        }
    })
    .as_ref()
}

fn read() -> Result<List, String> {
    let path = super::assets::e_to_yo()?;
    let text = std::fs::read_to_string(&path).map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
    parse(&text, &path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list_of(text: &str) -> List {
        parse(text, Path::new("e-to-yo-ru-overrides.txt")).unwrap()
    }

    #[test]
    fn a_word_written_with_ё_is_forced_and_with_е_kept() {
        let l = list_of("счёт\nвсе\n");
        assert_eq!(l.word("счет"), Some(Some("счёт")));
        assert_eq!(l.word("все"), Some(None));
        assert_eq!(l.word("осел"), None, "the list does not have the word");
        assert_eq!(l.word("счёт"), None, "a word with ё is what fix is not called for");
    }

    #[test]
    fn a_stem_covers_every_word_that_begins_with_it_the_longest_first() {
        let l = list_of("трёх-\nчетырёх-\n");
        assert_eq!(l.stem("трехкомнатный"), Some(("трёх".len(), "трёх")));
        assert_eq!(l.stem("трех"), Some(("трёх".len(), "трёх")), "a stem catches even the bare word");
        assert_eq!(l.stem("четырехкомнатный"), Some(("четырёх".len(), "четырёх")));
        assert!(l.stem("смоделированный").is_none(), "a stem begins a word, it is not looked for inside one");
        // the longest first
        let l = list_of("трёх-\nтрёхк-\n");
        assert_eq!(l.stem("трехкомнатный").map(|(_, said)| said), Some("трёхк"));
        assert_eq!(l.stem("трехтомный").map(|(_, said)| said), Some("трёх"));
    }

    #[test]
    fn comments_capitals_and_whitespace_are_fine() {
        let l = list_of("# head\n\n  ВСЁ-   # всё\n\n\tЧЕТВЁРТУЮ\t# said with its ё\n");
        assert_eq!(l.entries, 2);
        assert_eq!(l.stem("всеединство"), Some(("все".len(), "всё")));
        assert_eq!(l.word("четвертую"), Some(Some("четвёртую")));
    }

    #[test]
    fn what_is_not_an_entry() {
        let error = |text: &str| parse(text, Path::new("t")).err().unwrap();
        assert!(error("всё всё\n").contains("one entry per line"));
        assert!(error("-\n").contains("nothing in front of the hyphen"));
        assert!(error("всё-и\n").contains("not a Russian letter"));
        assert!(error("snow\n").contains("not a Russian letter"));
        assert!(error("веда-\n").contains("a stem has to be written with ё"));
        assert!(error("мир\n").contains("no е in it"));
        assert!(parse("всё-\n\n\n", Path::new("t")).is_ok());
    }
}
