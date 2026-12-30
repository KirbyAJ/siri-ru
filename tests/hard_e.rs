//! `assets/hard-e-ru.txt`: the words and stems in which е is said as э, with a hard consonant
//! in front.  The list is there, and the front-end reads a listed word as Apple's voice does
//! and leaves every other word to its rules.  No model is run, so this is fast.

use siri_ru::assets;
use siri_ru::g2p_ru;
use siri_ru::hard_e::{load, positions, FILE_NAME};
use siri_ru::voice::load_phone_map;
use std::collections::HashMap;

fn phone_map() -> HashMap<String, i32> {
    load_phone_map(&assets::voice_dir().expect("assets/voice")).expect("symmap.json")
}

/// The words of a short text: the phonemes of each, joined with spaces, punctuation left out.
fn said(text: &str) -> Vec<String> {
    g2p_ru::text_to_chunks(text, &phone_map())
        .iter()
        .flat_map(|c| c.split(|p| p == "#"))
        .filter(|w| !w.is_empty() && !matches!(w[0].as_str(), "," | "." | ":" | ";" | "!" | "?" | "~"))
        .map(|w| w.join(" "))
        .collect()
}

#[test]
fn the_list_is_there_and_loaded() {
    let (path, entries) = load().expect("assets/hard-e-ru.txt");
    assert!(path.ends_with(format!("assets/{}", FILE_NAME)), "looked in the assets: {}", path.display());
    assert!(entries >= 100, "{} entries in the list", entries);
    // loading again is the same file, not a second read
    assert_eq!(load().unwrap(), (path, entries));
}

#[test]
fn a_listed_word_is_said_with_a_hard_consonant_and_e_as_e() {
    // the stress is marked in the text, so that nothing but the list decides
    for (text, word) in [
        ("Моде+ль", "m ^ d E L"),
        ("Моде+ли", "m ^ d E L $"),
        ("Моде+лью", "m ^ d E L j Y"),
        ("Се+кс", "s E k s"),
        ("Те+ст", "t E s t"),
        ("Те+сты", "t E s t I"),
        ("Сте+нд", "s t E n t"),
        ("Те+мп", "t E m p"),
        ("Те+ннис", "t E N N $ s"),
        ("Интервь+ю", "$ n t I r V j U"),
        ("Эк+спресс", "I k s p r E s s"), // the real э of the word is no е to say as э
        ("Поэтэ+сса", "p @ I t E s s @"),
        ("Атэль+е", "@ t I L j e"), // the user's ear, not Apple's: it says the т softly
    ] {
        assert_eq!(said(text), [word], "{}", text);
    }
}

#[test]
fn an_unstressed_e_of_a_listed_word_is_the_reduced_e() {
    // the stress comes from the dictionary here (or from the suffix rules, which agree)
    assert_eq!(said("Сексуально"), ["s I k s J a L n @"]);
    assert_eq!(said("Сексолог"), ["s I k s o l @ k"]);
    assert_eq!(said("Интернет"), ["$ n t I r n E t"]);
    assert_eq!(said("Тенденция"), ["t I n d E n c I I"]);
    assert_eq!(said("Модельерный"), ["m @ d I L j e r n I j"]);
}

#[test]
fn the_words_that_are_not_listed_keep_their_soft_consonant() {
    // other words that begin like a listed one
    for (text, word) in [
        ("Те+сто", "T e s t @"),
        ("Температу+ра", "T $ m P $ r ^ t u r @"),
        ("Се+тка", "C e t k @"),
        ("Не+т", "N e t"),
        ("Интере+с", "$ N T $ R e s"),
        // and the rest of a family that Apple's voice says softly
        ("Модели+ровать", "m @ D $ L i r @ v @ T"),
        ("Смодели+ровать", "s m @ D $ L i r @ v @ T"),
        ("Пате+нтный", "p ^ T e n t n I j"),
    ] {
        assert_eq!(said(text), [word], "{}", text);
    }
    assert_eq!(positions("температура"), Vec::<usize>::new());
    assert_eq!(positions("моделировать"), Vec::<usize>::new());
}

#[test]
fn the_list_wins_over_the_measured_pronunciations() {
    // моделей and тесты are in the measured table of g2p_ru.rs; the list reads them by its
    // rules, which is what Apple's voice says (модэле́й, тэ́сты)
    assert_eq!(said("Моделей"), ["m ^ d E L $ j"]);
    assert_eq!(said("Тесты"), ["t E s t I"]);
}
