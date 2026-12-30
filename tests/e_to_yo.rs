//! `assets/e-to-yo-ru-overrides.txt`: the words that keep their е, and the words and stems
//! said with their ё whatever is written.  The list is there and decides before the rule,
//! the rule asks the stress dictionary for every other е.  No model is run, so this is fast.

use siri_ru::e_to_yo::{fix, load, FILE_NAME};

#[test]
fn the_list_is_there_and_loaded() {
    let (path, entries) = load().expect("assets/e-to-yo-ru-overrides.txt");
    assert!(path.ends_with(format!("assets/{}", FILE_NAME)), "looked in the assets: {}", path.display());
    assert!(entries >= 20, "{} entries in the list", entries);
    // loading again is the same file, not a second read
    assert_eq!(load().unwrap(), (path, entries));
}

#[test]
fn the_list_keeps_the_words_it_is_given_with_е() {
    // both readings are words of their own (все - всё, вес - вёз, сел - сёл, осел - осёл,
    // мел - мёл, лет - лёт), and the е can be the reading meant
    for w in ["все", "вес", "сел", "осел", "ель", "мел", "лет", "летом", "летнее", "смел", "плен", "села", "звезды"] {
        assert_eq!(fix(w), w, "{}", w);
    }
}

#[test]
fn the_list_says_the_words_and_stems_it_is_given_with_ё() {
    // whole forms: the dictionary stresses their е-forms wrongly (черных 1, озера 0,
    // четвертую 2), so the rule leaves them to the list
    assert_eq!(fix("черных"), "чёрных");
    assert_eq!(fix("озера"), "озёра");
    assert_eq!(fix("четвертую"), "четвёртую");
    // a stem says every word that begins with it with its ё, also one the dictionary has
    // neither spelling of (трехабв: the rule cannot, its variant трёхабв is not in the
    // dictionary); the rest of the word is untouched
    assert_eq!(fix("трехабв"), "трёхабв");
    assert_eq!(fix("четырехабв"), "четырёхабв");
}

#[test]
fn a_word_the_list_does_not_decide_is_left_to_the_rule() {
    // the ё-reading the dictionary has (надёжный), the word's own reading agreeing with it
    assert_eq!(fix("надежный"), "надёжный");
    assert_eq!(fix("ее"), "её");
    // a word the dictionary has neither spelling of is said with the variant it does have
    assert_eq!(fix("четырехсот"), "четырёхсот");
    // the е that is unstressed in its own reading stays: it is how an unstressed ё is
    // written (поднесено, решено)
    assert_eq!(fix("поднесено"), "поднесено");
    assert_eq!(fix("решено"), "решено");
    // and a word whose readings differ in stress besides (берег - берёг) stays
    assert_eq!(fix("берег"), "берег");
    // two е that could be ё: neither is taken
    assert_eq!(fix("железобетонный"), "железобетонный");
}
