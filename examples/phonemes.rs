//! The phonemes a text is spoken with, without running the acoustic model.
//!
//!     cargo run --release --example phonemes -- "Привет, мир! И днём и ночью кот учёный."
//!     cargo run --release --example phonemes -- --words "Там в облаках перед народом."

use siri_ru::{assets, voice};

const PUNCTUATION: [&str; 7] = [",", ".", ":", ";", "!", "?", "~"];

fn main() {
    let mut words = false;
    let mut text = String::new();
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--words" => words = true,
            other => text.push_str(other),
        }
    }
    if text.is_empty() {
        use std::io::Read;
        std::io::stdin().read_to_string(&mut text).expect("stdin");
    }

    // the front-end needs the voice's phoneme symbols only, not its models
    let phone_map = voice::load_phone_map(&assets::voice_dir().expect("assets/voice")).expect("symmap.json");
    siri_ru::stress_dict::load_overrides().expect("the stress overrides");
    siri_ru::hard_e::load().expect("the words in which е is said as э");
    for (n, chunk) in siri_ru::g2p_ru::text_to_chunks(&text, &phone_map).iter().enumerate() {
        if words {
            // one line per word: its phonemes, the words separated by `#`
            println!("sentence {}:", n + 1);
            // the punctuation comes in groups of its own, after a `#`
            for word in chunk.split(|p| p == "#").filter(|w| !w.is_empty() && !PUNCTUATION.contains(&w[0].as_str())) {
                println!("  {}", word.join(" "));
            }
        } else {
            println!("{}", chunk.join(" "));
        }
    }
}
