//! How fast the engine is: `cargo bench --bench synthesis` (or `make bench`).
//! Plain `std` timing, so that the benchmark needs no further dependencies.

use std::hint::black_box;
use std::time::Instant;
use siri_ru::{assets, text_to_chunks, voice::SiriVoice};

/// Four sentences, so that the threads have something to share.
const TEXT: &str = "Златая цепь на дубе том. И днём и ночью кот учёный. Всё ходит по цепи кругом. \
Идёт направо — песнь заводит, налево — сказку говорит.";

fn ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

fn main() {
    let voice = SiriVoice::load(&assets::voice_dir().expect("assets/voice: run from the repository")).expect("the voice");
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);

    // the front-end alone: no model involved
    let runs = 200;
    let t = Instant::now();
    for _ in 0..runs {
        black_box(text_to_chunks(&voice, TEXT, false).expect("phonemes"));
    }
    let front = t.elapsed() / runs;
    let chunks = text_to_chunks(&voice, TEXT, false).expect("phonemes");

    // the acoustic model alone
    let t = Instant::now();
    let mut frames = 0;
    for chunk in &chunks {
        let ids = chunk.iter().map(|p| voice.phone_map[p]).collect::<Vec<_>>();
        let (_, len, _, _) = voice.predict_mel(&ids, 1.0, 1.0).expect("mel");
        frames += len;
    }
    let fs2 = t.elapsed();

    // everything, on one thread and on every core; several runs, the shortest one counts
    let audio = |threads: usize| {
        (0..3)
            .map(|_| Instant::now())
            .map(|t| {
                let pcm = siri_ru::synthesize_chunks(&voice, &chunks, 1.0, 1.0, 42, 1.0, true, false, threads, false).expect("pcm");
                (t.elapsed(), pcm.len())
            })
            .min_by_key(|(d, _)| *d)
            .unwrap()
    };
    let (one, samples) = audio(1);
    let (all, _) = audio(threads);

    let seconds = |samples: usize| samples as f64 / 24000.0;
    println!("{} phonemes in {} chunks, {} ms of audio", chunks.iter().map(Vec::len).sum::<usize>(), chunks.len(), frames * 10);
    println!("front-end (text -> phonemes):   {:7.2} ms per sentence", ms(front));
    println!("FastSpeech2 (phonemes -> mel):  {:7.1} ms  ({:.1}x real time)", ms(fs2), frames as f64 * 10.0 / ms(fs2));
    println!("everything on 1 thread:         {:7.1} ms  ({:.1}x real time)", ms(one), ms(one) / (seconds(samples) * 1000.0));
    println!("everything on {} threads: {:7.1} ms  ({:.1}x real time)", threads, ms(all), ms(all) / (seconds(samples) * 1000.0));
}
