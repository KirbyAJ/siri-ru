//! Text to a WAV file, as the `siri-ru` binary does it.
//!
//!     cargo run --release --example say -- "Привет, мир!" hello.wav
//!     cargo run --release --example say -- assets/texts/russian.txt russian.wav

use siri_ru::{assets, synthesize_chunks, text_to_chunks, voice::SiriVoice, wav};
use std::path::Path;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (text, out) = match args.as_slice() {
        [text, out] => (text.clone(), out.clone()),
        _ => {
            eprintln!("usage: cargo run --release --example say -- <text or text file> <out.wav>");
            std::process::exit(2);
        }
    };
    // a name of an existing file is read as that file
    let text = match std::fs::read_to_string(&text) {
        Ok(file) => file,
        Err(_) => text,
    };

    let started = Instant::now();
    let voice = SiriVoice::load(&assets::voice_dir().expect("assets/voice")).expect("the voice loads");
    let chunks = text_to_chunks(&voice, &text, false).expect("phonemes");
    let pcm = synthesize_chunks(
        &voice,
        &chunks,
        /* rate */ 1.0,
        /* pitch */ 1.0,
        /* seed */ 42,
        /* sampling temperature */ 1.0,
        /* trim the silent edges */ true,
        /* verbose */ false,
        /* threads */ std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        /* vocode long sentences in pieces */ false,
    )
    .expect("pcm");

    wav::write_pcm16_mono(Path::new(&out), 24000, &pcm).expect("the WAV file is written");
    eprintln!(
        "{}: {} sentences, {:.2} s of audio in {:.2} s, voice {}",
        out,
        chunks.len(),
        pcm.len() as f64 / 24000.0,
        started.elapsed().as_secs_f64(),
        voice.name
    );
}
