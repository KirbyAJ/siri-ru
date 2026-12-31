//! The two stress files in `assets/`: the overrides have to be there and are asked first.

use siri_ru::stress_dict::{self, lookup, load_overrides, loaded, FILE_NAME, OVERRIDES_FILE_NAME};

#[test]
fn the_overrides_are_there_and_loaded() {
    let (path, words) = load_overrides().expect("assets/stress-ru-overrides.txt");
    assert!(path.ends_with(OVERRIDES_FILE_NAME), "{}", path.display());
    assert!(path.ends_with(format!("assets/{}", OVERRIDES_FILE_NAME)), "looked in the assets: {}", path.display());
    assert!(words >= 21, "{} words in the overrides", words);
    // loading again is the same file, not a second read
    assert_eq!(load_overrides().unwrap(), (path, words));
}

#[test]
fn the_overrides_decide_before_the_dictionary() {
    // the dictionary has времени 2 and гости 1; the overrides carry Apple's readings
    assert_eq!(lookup("времени").map(|(stress, _)| stress), Some(0));
    assert_eq!(lookup("гости").map(|(stress, _)| stress), Some(0));
    assert_eq!(lookup("nothing-of-the-sort-здесь"), None);
}

#[test]
fn the_overrides_take_the_common_reading_of_a_word_stressed_two_ways() {
    // потом́ (then), not по́том; го́сти (the guests), not гости́; жила́ (she lived), not жи́ла
    assert_eq!(lookup("потом").map(|(stress, _)| stress), Some(1));
    assert_eq!(lookup("времени").map(|(stress, _)| stress), Some(0));
    assert_eq!(lookup("гости").map(|(stress, _)| stress), Some(0));
    assert_eq!(lookup("жила").map(|(stress, _)| stress), Some(1));
    assert_eq!(lookup("личной").map(|(stress, _)| stress), Some(0));
    // большо́й, not бо́льший: больши́е as Apple's voice says it (tools/apple_says_stress.py)
    assert_eq!(lookup("большая").map(|(stress, _)| stress), Some(1));
    assert_eq!(lookup("большие").map(|(stress, _)| stress), Some(1));
    // така́я, not та́кая
    assert_eq!(lookup("такая").map(|(stress, _)| stress), Some(1));
}

#[test]
fn the_dictionary_is_found_when_it_is_built() {
    // it is generated (make stress-dict) and not part of the repository
    match loaded() {
        Some((path, forms)) => {
            assert!(path.ends_with(FILE_NAME), "{}", path.display());
            assert!(forms > 3_000_000, "{} word forms", forms);
            assert_eq!(stress_dict::lookup("повторить").map(|(stress, _)| stress), Some(2));
        }
        None => {
            let dir = siri_ru::assets::dir().unwrap();
            assert!(!dir.join(FILE_NAME).is_file(), "{} exists but is not loaded", dir.join(FILE_NAME).display());
        }
    }
}
