//! The engine against Apple's own rendering of the Russian text (`tests/data/original.wav`,
//! made with `say`) and against itself.  Synthesis needs an optimized build: in a debug
//! build these tests are skipped (a minute of speech takes several minutes there);
//! `cargo test --release` (and so `make test`) renders the whole text and compares it with
//! Apple's.

use siri_ru::{assets, synthesize_chunks, text_to_chunks, voice::SiriVoice};
use std::sync::OnceLock;

const PHRASE: &str = "Привет, мир! И днём и ночью кот учёный.";

fn voice() -> &'static SiriVoice {
    static VOICE: OnceLock<SiriVoice> = OnceLock::new();
    VOICE.get_or_init(|| {
        let dir = assets::voice_dir().expect("assets/voice");
        SiriVoice::load(&dir).expect("the voice loads")
    })
}

fn threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

fn render(text: &str, threads: usize) -> Vec<i16> {
    let chunks = text_to_chunks(voice(), text, false).expect("phonemes");
    synthesize_chunks(voice(), &chunks, 1.0, 1.0, 42, 1.0, true, false, threads, false).expect("pcm")
}

fn phrase() -> &'static [i16] {
    static PCM: OnceLock<Vec<i16>> = OnceLock::new();
    PCM.get_or_init(|| render(PHRASE, 1))
}

/// Rendering in a debug build takes minutes; `make test` runs these in release.
#[cfg_attr(debug_assertions, ignore = "renders audio: slow in a debug build, `make test` runs it in release")]
#[test]
fn the_same_text_gives_the_same_samples() {
    assert_eq!(phrase(), &render(PHRASE, 1));
}

#[cfg_attr(debug_assertions, ignore = "renders audio: slow in a debug build, `make test` runs it in release")]
#[test]
fn the_number_of_threads_does_not_change_the_audio() {
    assert_eq!(phrase(), &render(PHRASE, threads()));
}

#[cfg_attr(debug_assertions, ignore = "renders audio: slow in a debug build, `make test` runs it in release")]
#[test]
fn the_audio_is_a_second_give_or_take() {
    let seconds = phrase().len() as f64 / 24000.0;
    assert!((0.8..=4.0).contains(&seconds), "{} s of audio for {:?}", seconds, PHRASE);
}

#[cfg_attr(debug_assertions, ignore = "renders audio: slow in a debug build, `make test` runs it in release")]
#[test]
fn no_sample_reaches_full_scale() {
    // a sample of -1.0 used to be drawn about once in 290 s of audio: a crack in a pause
    assert!(phrase().iter().all(|&s| s.abs() < 32000), "a sample at full scale");
    assert!(phrase().iter().any(|&s| s.abs() > 8000), "the phrase is not silent");
}

#[cfg(not(debug_assertions))]
mod apples_say {
    use super::*;
    use std::path::PathBuf;

    fn repo(rel: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel)
    }

    fn russian_text() -> String {
        std::fs::read_to_string(repo("assets/texts/russian.txt")).expect("assets/texts/russian.txt")
    }

    fn russian() -> &'static [i16] {
        static PCM: OnceLock<Vec<i16>> = OnceLock::new();
        PCM.get_or_init(|| render(&russian_text(), threads()))
    }

    fn apple() -> &'static [i16] {
        static PCM: OnceLock<Vec<i16>> = OnceLock::new();
        PCM.get_or_init(|| {
            let bytes = std::fs::read(repo("tests/data/original.wav")).expect("tests/data/original.wav");
            let (rate, pcm) = read_wav(&bytes);
            assert_eq!(rate, 24000, "Apple's recording is 24 kHz mono like ours");
            pcm
        })
    }

    #[test]
    fn the_text_takes_as_long_as_apples_say() {
        let (ours, theirs) = (russian().len(), apple().len());
        assert!(
            (ours as f64 - theirs as f64).abs() <= 0.01 * theirs as f64,
            "ours {} samples, Apple's {}: {:+.2} %",
            ours,
            theirs,
            100.0 * (ours as f64 - theirs as f64) / theirs as f64
        );
    }

    #[test]
    fn the_pauses_are_apples_pauses() {
        let (ours, theirs) = (pauses(russian()), pauses(apple()));
        assert!(
            (ours.silence - theirs.silence).abs() <= 0.75,
            "silence: ours {:.2} s, Apple's {:.2} s",
            ours.silence,
            theirs.silence
        );
        assert!(
            (ours.segments as i32 - theirs.segments as i32).abs() <= 4,
            "speech segments: ours {}, Apple's {}",
            ours.segments,
            theirs.segments
        );
    }

    #[test]
    fn no_sample_reaches_full_scale_over_a_whole_text() {
        assert!(russian().iter().all(|&s| s.abs() < 32000), "a sample at full scale");
    }

    /// (sample rate, samples) of a RIFF/WAVE file with 16-bit mono PCM data.
    fn read_wav(bytes: &[u8]) -> (u32, Vec<i16>) {
        assert_eq!(&bytes[..4], b"RIFF", "not a RIFF file");
        assert_eq!(&bytes[8..12], b"WAVE", "not a WAVE file");
        let u32_at = |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        let u16_at = |i: usize| u16::from_le_bytes([bytes[i], bytes[i + 1]]) as usize;
        let mut i = 12;
        let mut rate = None;
        while i + 8 <= bytes.len() {
            let len = u32_at(i + 4) as usize;
            match &bytes[i..i + 4] {
                b"fmt " => {
                    assert_eq!(u16_at(i + 10), 1, "not mono");
                    assert_eq!(u16_at(i + 22), 16, "not 16-bit");
                    rate = Some(u32_at(i + 12));
                }
                b"data" => {
                    let pcm = bytes[i + 8..i + 8 + len].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
                    return (rate.expect("the fmt chunk comes first"), pcm);
                }
                _ => {}
            }
            i += 8 + len + len % 2;
        }
        panic!("no data chunk");
    }

    struct Pauses {
        segments: usize,
        silence: f64,
    }

    /// Speech runs separated by silence: a 10 ms piece is silent when it is 45 dB below the
    /// loudest one.
    fn pauses(pcm: &[i16]) -> Pauses {
        let energy: Vec<f64> = pcm
            .chunks(240)
            .map(|frame| {
                let mean = frame.iter().map(|&s| (s as f64 / 32768.0) * (s as f64 / 32768.0)).sum::<f64>() / frame.len() as f64;
                10.0 * (mean + 1e-12).log10()
            })
            .collect();
        let peak = energy.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let floor = peak - 45.0;
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut start = None;
        for (i, &e) in energy.iter().enumerate() {
            if e > floor {
                if start.is_none() {
                    start = Some(i);
                }
            } else if let Some(a) = start {
                runs.push((a, i + 1));
                start = None;
            }
        }
        if let Some(a) = start {
            runs.push((a, energy.len()));
        }
        // a gap shorter than 120 ms is a stop consonant, a run shorter than 30 ms is nothing
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for run in runs {
            if let Some(last) = merged.last_mut() {
                if run.0 - last.1 < 12 {
                    last.1 = run.1;
                    continue;
                }
            }
            merged.push(run);
        }
        let speech: usize = merged.iter().filter(|&&(a, b)| b - a >= 3).map(|&(a, b)| b - a).sum();
        Pauses { segments: merged.iter().filter(|&&(a, b)| b - a >= 3).count(), silence: (energy.len() - speech) as f64 * 0.010 }
    }
}
