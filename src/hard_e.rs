//! е said as э: `assets/hard-e-ru.txt`, the words and stems in which the voice does it.

// ============================================================================
// е as э
//
// Russian softens the consonant before е, and the letter-to-sound rules do the same
// (те́сто, де́ло, ме́ра).  A word taken from another language may keep the consonant hard
// and say its е as э instead: моде́ль is модэ́ль, секс is сэкс, се́ксуально is сэксуально.
// Which words do is no rule - те́ст, but те́сто; стенд, but сте́пень - so they are listed
// in `assets/hard-e-ru.txt`.  That file comes with siri-ru and is yours to edit, like the
// stress overrides; what Apple's own voice does was measured for it (see its head).
//
// One entry per line, written as it sounds: э where the е is said [э], the rest as
// spelled.  From `#` on a line is a comment.
//
//   сэкс-      a stem: every word that begins with it, whatever follows (се́кс,
//              се́ксуально, сексоло́г)
//   тэмп       a word: this word form alone (те́мп, but температу́ра)
//
// An entry written without any э (модель-) says every е of it as э.  A word that matches
// has its е turned into э before the letter-to-sound rules run, so the consonant in front
// stays hard and the vowel is what the rules make of э: E under the stress, I elsewhere
// (модэль -> "m ^ d E L", сэксуально -> "s I k s J a L n @").  An entry and a word are
// compared as if both were written with е throughout, so the э of an entry goes with a
// real э of the word too (экспрэс-: экспре́сс, экспресси́вный); only an е is said as э.
//
// What the voice does is word by word, so a stem is only safe where every word that
// begins with it is said the same way: моде́ль and моде́ли are hard, модели́ровать is not,
// and those are single words in the list.  A stem is looked for at the beginning of a
// word only: секс is hard, but in гетеросексуа́льный the voice says it soft.
// ============================================================================

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const FILE_NAME: &str = "hard-e-ru.txt";

fn is_ru_vowel(c: char) -> bool {
    matches!(c, 'а' | 'е' | 'ё' | 'и' | 'о' | 'у' | 'ы' | 'э' | 'ю' | 'я')
}

fn is_ru_letter(c: char) -> bool {
    matches!(c, 'а'..='я' | 'ё')
}

struct Dict {
    /// A word form, and the positions of its letters that are said as э.
    words: HashMap<String, Vec<usize>>,
    /// The stems with their positions, the longest first.
    stems: Vec<(String, Vec<usize>)>,
    entries: usize,
    path: PathBuf,
}

/// One line of the file: `(stem, letters with every э written as е, positions of the э)`.
fn parse_entry(entry: &str) -> Result<(bool, String, Vec<usize>), String> {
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
    // without any э every е is said as э
    let marked: Vec<usize> = chars.iter().enumerate().filter(|(_, &c)| c == 'э').map(|(i, _)| i).collect();
    let hard = if marked.is_empty() { chars.iter().enumerate().filter(|(_, &c)| c == 'е').map(|(i, _)| i).collect() } else { marked };
    if !chars.iter().enumerate().any(|(i, &c)| c == 'е' || (c == 'э' && i > 0 && !is_ru_vowel(chars[i - 1]))) {
        return Err("there is no е in it that could be said as э: an э after a hard consonant is what the rules read anyway".to_string());
    }
    let letters: String = chars.iter().map(|&c| if c == 'э' { 'е' } else { c }).collect();
    Ok((stem, letters, hard))
}

fn parse(text: &str, path: &Path) -> Result<Dict, String> {
    let mut words: HashMap<String, Vec<usize>> = HashMap::new();
    let mut stems: Vec<(String, Vec<usize>)> = Vec::new();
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
        let (stem, letters, hard) = parse_entry(entry).map_err(|what| bad(&what))?;
        entries += 1;
        if stem {
            match stems.iter_mut().find(|(s, _)| *s == letters) {
                Some(old) => old.1 = hard,
                None => stems.push((letters, hard)),
            }
        } else {
            words.insert(letters, hard);
        }
    }
    stems.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    Ok(Dict { words, stems, entries, path: path.to_path_buf() })
}

impl Dict {
    /// The positions of the letters of `word` that are said as э: a word before any stem,
    /// and of the stems the longest that the word begins with.  An entry is compared with
    /// the word as if both were written with е throughout, so its э goes with a real э of
    /// the word (экспресс, поэтесса) as well as with an е - and only an е is said as э.
    fn get(&self, word: &str) -> Vec<usize> {
        if !word.contains('э') {
            return self.words.get(word).cloned().unwrap_or_else(|| {
                self.stems.iter().find(|(stem, _)| word.starts_with(stem.as_str())).map_or_else(Vec::new, |(_, hard)| hard.clone())
            });
        }
        let letters: Vec<char> = word.chars().collect();
        let key: String = letters.iter().map(|&c| if c == 'э' { 'е' } else { c }).collect();
        let only_e = |hard: &[usize]| hard.iter().copied().filter(|&i| letters.get(i) == Some(&'е')).collect::<Vec<_>>();
        if let Some(hard) = self.words.get(&key) {
            return only_e(hard);
        }
        self.stems.iter().find(|(stem, _)| key.starts_with(stem.as_str())).map_or_else(Vec::new, |(_, hard)| only_e(hard))
    }
}

static DICT: OnceLock<Option<Dict>> = OnceLock::new();

/// The positions (in letters, from 0) of the е of `word` (lower case, letters only) that
/// are said as э.  Empty for a word that is not listed.  The file is read once, by the
/// first word that asks.
pub fn positions(word: &str) -> Vec<usize> {
    dict().map(|d| d.get(word)).unwrap_or_default()
}

/// (path, number of entries) of the list, reading it first if necessary.  Unlike the
/// stress dictionary it has to be there, so a missing or malformed file is an error.
pub fn load() -> Result<(PathBuf, usize), String> {
    if let Some(dict) = DICT.get().and_then(|d| d.as_ref()) {
        return Ok((dict.path.clone(), dict.entries));
    }
    let dict = read()?;
    let info = (dict.path.clone(), dict.entries);
    let _ = DICT.set(Some(dict));
    Ok(info)
}

/// The list, read without an error report when nobody asked for one at start-up.
fn dict() -> Option<&'static Dict> {
    DICT.get_or_init(|| match read() {
        Ok(dict) => Some(dict),
        Err(e) => {
            eprintln!("Warning: ignoring the е as э list, {}", e);
            None
        }
    })
    .as_ref()
}

fn read() -> Result<Dict, String> {
    let path = super::assets::hard_e()?;
    let text = std::fs::read_to_string(&path).map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
    parse(&text, &path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dict_of(text: &str) -> Dict {
        parse(text, Path::new("hard-e-ru.txt")).unwrap()
    }

    fn positions_of(text: &str, word: &str) -> Vec<usize> {
        dict_of(text).get(word)
    }

    #[test]
    fn a_word_is_only_itself_and_a_stem_every_word_that_begins_with_it() {
        let d = dict_of("тэмп\nмодэль\nсэкс-\n");
        assert_eq!(d.get("темп"), vec![1]);
        assert_eq!(d.get("темпа"), Vec::<usize>::new(), "a word is one word form");
        assert!(d.get("температура").is_empty());
        assert_eq!(d.get("модель"), vec![3]);
        assert!(d.get("модели").is_empty(), "модели is another word form, and may be said otherwise");
        assert!(d.get("смоделировать").is_empty());
        assert_eq!(d.get("секс"), vec![1]);
        assert_eq!(d.get("сексуально"), vec![1]);
        assert_eq!(d.get("сексолог"), vec![1]);
        assert!(d.get("гетеросексуальный").is_empty(), "a stem begins a word, it is not looked for inside one");
    }

    #[test]
    fn a_word_comes_before_a_stem_and_the_longest_stem_first() {
        assert_eq!(positions_of("тэнд-\nтэндэр-\n", "тендеры"), vec![1, 4]);
        assert_eq!(positions_of("тэнд-\nтэндэр-\n", "тенденциозный"), vec![1]);
        assert_eq!(positions_of("тэнд-\nтэндэнция\n", "тенденция"), vec![1, 4]);
        assert_eq!(positions_of("тэндэнция\nтэнд-\n", "тенденциозный"), vec![1]);
    }

    #[test]
    fn without_any_mark_every_e_is_said_as_e() {
        assert_eq!(positions_of("модель-\n", "моделью"), vec![3]);
        assert_eq!(positions_of("детектив\n", "детектив"), vec![1, 3]);
        assert_eq!(positions_of("ТЕННИС\n", "теннис"), vec![1]);
        // but a marked one keeps its other е soft
        assert_eq!(positions_of("тэрап-\n", "терапевт"), vec![1]);
        assert_eq!(positions_of("тэрап-\n", "терапия"), vec![1]);
    }

    #[test]
    fn an_e_of_the_entry_goes_with_a_real_e_of_the_word_and_only_an_e_is_said_as_e() {
        assert_eq!(positions_of("экспрэс-\n", "экспресс"), vec![5]);
        assert_eq!(positions_of("экспрэс-\n", "экспрессивный"), vec![5]);
        assert_eq!(positions_of("поэтэс-\n", "поэтесса"), vec![4]);
        assert!(positions_of("мэр\n", "мэр").is_empty(), "the э of мэр is what the rules read anyway");
        assert_eq!(positions_of("мэр\n", "мер"), vec![1], "the entry is read as written for the word's е");
        assert_eq!(positions_of("фуэтэ-\n", "фуэте"), vec![4]);
    }

    #[test]
    fn comments_capitals_and_whitespace_are_fine() {
        let d = dict_of("# head\n\n  Модэл-   # моде́ль\n\tТЕСТ\t# тэст\n");
        assert_eq!(d.entries, 2);
        assert_eq!(d.get("модель"), vec![3]);
        assert_eq!(d.get("тест"), vec![1]);
    }

    #[test]
    fn what_is_not_an_entry() {
        let error = |text: &str| parse(text, Path::new("t")).err().unwrap();
        assert!(error("модэль модэль\n").contains("one entry per line"));
        assert!(error("-\n").contains("nothing in front of the hyphen"));
        assert!(error("мо-дел\n").contains("not a Russian letter"));
        assert!(error("model\n").contains("not a Russian letter"));
        assert!(error("ирис\n").contains("no е in it"));
        assert!(error("аоия\n").contains("no е in it"));
        assert!(parse("модэль-\n\n\n", Path::new("t")).is_ok());
    }
}
