//! The voice: Siri's Russian voice (Yelena), loaded from its directory and spoken.
//!
//! [`SiriVoice::load`] reads the directory, [`text_to_chunks`] turns text into the voice's
//! phonemes, and [`synthesize_chunks`] / [`stream_chunks`] turn those into 24 kHz PCM.

use super::{espresso, g2p_ru, mini_json};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

// ============================================================================
// Siri Voice Engine: Siri's Russian voice (Yelena), an Espresso voice directory
//   fastspeech2/{encoder,decoder}/model.espresso.{net,weights} + the WaveRNN
//   wavernn_*.espresso.{net,weights}  (see `espresso`)
// ============================================================================
pub struct SiriVoice {
    /// The phoneme symbols of the voice and their token IDs (`symmap.json`).
    pub phone_map: HashMap<String, i32>,
    pub fs2: espresso::EspressoFastSpeech2,
    pub vocoder: espresso::EspressoWaveRnn,
    /// The voice's name, as `Info.plist` has it.
    pub name: String,
}

pub const ESPRESSO_WRNN_NET: &str = "wavernn_h448_s0.0_fp32.sub2.gumbel.16.espresso.net";
pub const ESPRESSO_WRNN_WEIGHTS: &str = "wavernn_h448_s0.0_fp32.sub2.gumbel.16.espresso.weights";

/// Apple's `TacotronAlignment::trim_silences`, measured against the length of Apple's own
/// output: the leading pause is cut tightly (frames more than 6.3 dB below the loudest frame),
/// while at the end the natural decay is kept until it reaches the silence floor.
/// Returns the `(start, end)` mel-frame range to keep (end exclusive).  The caller vocodes
/// the FULL mel and cuts the audio afterwards, so the vocoder is primed by the pause frames
/// and every phrase begins with a natural onset instead of a cold start.
/// The phoneme symbols of the voice in `voice_dir` and their token IDs, from `symmap.json`.
/// The front-end alone needs nothing else of the voice.
pub fn load_phone_map(voice_dir: &Path) -> Result<HashMap<String, i32>, String> {
    let symmap = voice_dir.join("symmap.json");
    let text = fs::read_to_string(&symmap).map_err(|e| format!("Failed to read {:?}: {}", symmap, e))?;
    mini_json::parse_phone_map(&text).map_err(|e| format!("Bad phone map in {:?}: {}", symmap, e))
}

fn trim_silence(mel: &[f32], dec_len: usize) -> Option<(usize, usize)> {
    const LEAD_DB: f32 = 6.3;
    const TAIL_DB: f32 = 3.0;
    let energy: Vec<f32> = mel[..dec_len * 80]
        .chunks_exact(80)
        .map(|fr| {
            let acc: f32 = fr.iter().map(|v| v * v).sum();
            10.0 * (acc / 80.0 + 1e-12).log10()
        })
        .collect();
    let peak = energy.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sorted = energy.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let floor = sorted[sorted.len() / 10];
    let first = energy.iter().position(|&e| e > peak - LEAD_DB)?;
    let last = energy.iter().rposition(|&e| e > floor + TAIL_DB)?;
    let end = (last + 1).max(first + 1).min(dec_len);
    if end > first && (first > 0 || end < dec_len) {
        Some((first, end))
    } else {
        None
    }
}

/// Raised-cosine fade-in/out (4 ms) so a trimmed chunk cannot click against the
/// neighbouring inter-sentence silence, whatever the samples at the cut are.
fn fade_edges(pcm: &[i16], n: usize) -> Vec<i16> {
    let n = n.min(pcm.len() / 2);
    let mut out = pcm.to_vec();
    for i in 0..n {
        let g = 0.5 * (1.0 - (std::f32::consts::PI * i as f32 / n as f32).cos());
        out[i] = (out[i] as f32 * g) as i16;
        let j = out.len() - 1 - i;
        out[j] = (out[j] as f32 * g) as i16;
    }
    out
}

impl SiriVoice {
    /// Loads the voice directory, Siri's ru-RU voice copied by hand from
    /// `/System/Library/AssetsV2/com_apple_MobileAsset_UAF_Siri_TextToSpeech/`.
    pub fn load(voice_dir: &Path) -> Result<Self, String> {
        // 1. Phone map
        let phone_map = load_phone_map(voice_dir)?;

        // 2. Acoustic model + vocoder
        if !voice_dir.join("fastspeech2/encoder/model.espresso.net").is_file() {
            return Err(format!(
                "{:?} is not an Espresso voice directory (needs fastspeech2/ and the WaveRNN .espresso.* files)",
                voice_dir
            ));
        }
        let fs2 = espresso::EspressoFastSpeech2::load(&voice_dir.join("fastspeech2"))?;
        let vocoder = espresso::EspressoWaveRnn::load(
            &voice_dir.join(ESPRESSO_WRNN_NET),
            &voice_dir.join(ESPRESSO_WRNN_WEIGHTS),
        )?;

        // 3. Display name from Info.plist (MobileAssetProperties)
        let mut name = voice_dir
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "voice".to_string());
        if let Ok(plist) = fs::read_to_string(voice_dir.join("Info.plist")) {
            if let Some(n) = plist_get(&plist, "Name") {
                name = n;
            } else if let Some(n) = plist_get(&plist, "CFBundleName") {
                name = n;
            }
        }

        Ok(Self { phone_map, fs2, vocoder, name })
    }

    fn synthesize_chunk(
        &self,
        phones: &[String],
        rate: f32,
        pitch: f32,
        seed: u64,
        temp: f32,
        trim: bool,
        verbose: bool,
    ) -> Result<Vec<i16>, String> {
        let t0 = Instant::now();
        let ids = self.phone_ids(phones)?;
        let (mel, dec_len, align, mel_shape) = self.predict_mel(&ids, rate, pitch)?;
        let t_fs2 = t0.elapsed();

        let t1 = Instant::now();
        let pcm = self.vocode_mel(&mel, dec_len, seed, temp, trim, verbose);
        let t_wrnn = t1.elapsed();

        if verbose {
            let mut durs = Vec::with_capacity(align.len());
            let mut prev = 0;
            for &a in &align {
                durs.push(a - prev);
                prev = a;
            }
            eprintln!("  phonemes ({}): {}", phones.len(), phones.join(" "));
            eprintln!("  token IDs: {:?}", ids);
            let durs_total: i32 = durs.iter().sum();
            eprintln!("  durations (10ms frames): {:?} (total={}{})", durs, durs_total,
                if durs_total as usize != dec_len { format!(", {} after trimming silence", dec_len) } else { String::new() });
            eprintln!(
                "  mel shape: {:?}, FastSpeech2: {:.1}ms, WaveRNN: {:.1}ms ({:.2}s audio)",
                mel_shape,
                t_fs2.as_secs_f64() * 1000.0,
                t_wrnn.as_secs_f64() * 1000.0,
                pcm.len() as f64 / 24000.0
            );
        }
        Ok(pcm)
    }

    /// Phoneme symbols -> their token IDs in this voice.
    fn phone_ids(&self, phones: &[String]) -> Result<Vec<i32>, String> {
        phones
            .iter()
            .map(|p| {
                self.phone_map
                    .get(p)
                    .map(|&id| id as i32)
                    .ok_or_else(|| format!("Phoneme '{}' not in voice phone_map", p))
            })
            .collect()
    }

    /// Token IDs -> `[dec_len, 80]` Mel spectrogram, the FastSpeech2 encoder and decoder:
    /// the mel, its length in frames, the alignment and the shape (the last two for `--verbose`).
    pub fn predict_mel(
        &self,
        ids: &[i32],
        rate: f32,
        pitch: f32,
    ) -> Result<(Vec<f32>, usize, Vec<i32>, Vec<usize>), String> {
        let (mel, dec_len, align) = self.fs2.infer(ids, rate, pitch)?;
        Ok((mel, dec_len, align, vec![1, dec_len, 80]))
    }

    /// Mel spectrogram -> PCM in one pass.  The whole prediction is vocoded, pauses
    /// included: the pause frames prime the vocoder, so each phrase starts with a natural
    /// onset instead of a cold start.
    fn vocode_mel(&self, mel: &[f32], dec_len: usize, seed: u64, temp: f32, trim: bool, verbose: bool) -> Vec<i16> {
        let full = self.vocoder.vocode(mel, dec_len, seed, temp);
        self.cut_silence(full, mel, dec_len, trim, verbose)
    }

    /// The silent edges Apple's own output does not have either.
    fn cut_silence(&self, full: Vec<i16>, mel: &[f32], dec_len: usize, trim: bool, verbose: bool) -> Vec<i16> {
        match if trim { trim_silence(mel, dec_len) } else { None } {
            Some((a, b)) => {
                if verbose {
                    eprintln!("  trimmed silence: kept mel frames {}..{} of {}", a, b, dec_len);
                }
                const FRAME: usize = 240;
                fade_edges(&full[a * FRAME..b.min(dec_len) * FRAME], 96)
            }
            None => full,
        }
    }

    /// Mel spectrogram -> PCM in `segments` pieces made at once.  Every
    /// piece is vocoded from `WARM_UP` frames ahead of where its output begins and the joins
    /// are cross-faded over `CROSSFADE` frames.  The pieces never converge to the one-pass
    /// waveform (measured: it differs in every sample, even with greedy sampling), so this
    /// is faster for a long sentence, but not reproducible sample for sample.
    fn vocode_mel_split(
        &self,
        mel: &[f32],
        dec_len: usize,
        seed: u64,
        temp: f32,
        trim: bool,
        segments: usize,
    ) -> Vec<i16> {
        const WARM_UP: usize = 8;
        const CROSSFADE: usize = 2;
        const FRAME: usize = 240;
        let vocoder = &self.vocoder;
        let bounds: Vec<usize> = (0..=segments.max(1)).map(|k| k * dec_len / segments.max(1)).collect();
        let parts: Vec<Vec<i16>> = std::thread::scope(|scope| {
            let running: Vec<_> = bounds
                .windows(2)
                .enumerate()
                .map(|(k, b)| {
                    // the output of a piece starts inside the piece before it, for the cross-fade
                    let start = b[0].saturating_sub(WARM_UP);
                    let valid_from = b[0] - CROSSFADE.min(b[0] - start) * usize::from(k > 0);
                    let (v, m) = (vocoder, mel);
                    scope.spawn(move || v.vocode_range(m, start, valid_from, b[1], seed, temp))
                })
                .collect();
            running.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut pcm = parts[0].clone();
        for part in &parts[1..] {
            let (lead, rest) = part.split_at(CROSSFADE * FRAME);
            let first = pcm.len() - lead.len();
            for (i, &s) in lead.iter().enumerate() {
                let g = (i + 1) as f32 / (lead.len() + 1) as f32;
                pcm[first + i] = (pcm[first + i] as f32 * (1.0 - g) + s as f32 * g) as i16;
            }
            pcm.extend_from_slice(rest);
        }
        self.cut_silence(pcm, mel, dec_len, trim, false)
    }
}

/// Runs `n` jobs on up to `workers` threads, worker w taking every w-th job; the results
/// keep the jobs' order.
fn run_jobs<T: Send>(n: usize, workers: usize, job: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let workers = workers.max(1).min(n);
    let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
    std::thread::scope(|scope| {
        let running: Vec<_> = (0..workers)
            .map(|w| {
                let job = &job;
                scope.spawn(move || (w..n).step_by(workers).map(|i| job(i)).collect::<Vec<_>>())
            })
            .collect();
        for (w, result) in running.into_iter().enumerate() {
            for (k, value) in result.join().unwrap().into_iter().enumerate() {
                out[w + k * workers] = Some(value);
            }
        }
    });
    out.into_iter().map(|v| v.expect("every job belongs to a worker")).collect()
}

/// Minimal `<key>value</key>` extractor for the voice Info.plist.
fn plist_get(plist: &str, key: &str) -> Option<String> {
    let open = format!("<key>{}</key>", key);
    let idx = plist.find(&open)?;
    let rest = &plist[idx + open.len()..];
    let start = rest.find('>')? + 1;
    let end = rest[start..].find('<')? + start;
    Some(rest[start..end].trim().to_string())
}

// ============================================================================
// CLI Entrypoint
// ============================================================================
// ============================================================================
// Text -> PCM, shared by the one-shot command line and the server
// ============================================================================

/// Text -> phoneme chunks through the voice's own front-end.  `raw_phonemes` means the
/// input already is space-separated phoneme symbols.
pub fn text_to_chunks(voice: &SiriVoice, text: &str, raw_phonemes: bool) -> Result<Vec<Vec<String>>, String> {
    if raw_phonemes {
        let parse = |p: &str| -> Result<Vec<String>, String> {
            let mut out: Vec<String> = Vec::new();
            for tok in p.split_whitespace() {
                if !voice.phone_map.contains_key(tok) {
                    return Err(format!("Unknown phoneme symbol '{}'", tok));
                }
                out.push(tok.to_string());
            }
            if out.last().map(|s| s.as_str()) != Some("~") {
                out.push("~".to_string());
            }
            Ok(out)
        };
        Ok(vec![parse(text)?])
    } else {
        Ok(g2p_ru::text_to_chunks(text, &voice.phone_map))
    }
}

/// Silence between two chunks, in samples.  In Apple's own audio a sentence end (`.`, `!`,
/// `?`) is followed by about 300 ms of silence and a clause mark by 250 to 280 ms; the
/// quiet end of the chunk before is part of that, so less is added here.
pub const PAUSE_AFTER_SENTENCE: usize = 24000 * 200 / 1000;
pub const PAUSE_AFTER_CLAUSE: usize = 24000 * 170 / 1000;

/// The silence that follows a chunk: it ends with `.`, `!` or `?`, or with the clause mark
/// at which a sentence too long for the acoustic model was cut.
pub fn pause_after(chunk: &[String]) -> usize {
    match chunk.iter().rev().skip_while(|p| p.as_str() == "~").next().map(String::as_str) {
        Some("." | "!" | "?") => PAUSE_AFTER_SENTENCE,
        Some("," | ":" | ";") => PAUSE_AFTER_CLAUSE,
        _ => 0,
    }
}

/// Phoneme chunks -> one 24 kHz PCM stream.  Sentences are separated by silence as in
/// Apple's own output (`pause_after`), and every chunk is vocoded with its own seed offset.
///
/// Synthesis only reads the voice, so the chunks are made on
/// `threads` threads at once when there are several.  Every chunk is independent, so the
/// result is the same as the sequential one.  With `split`, a text of fewer chunks than
/// threads has every chunk vocoded in several pieces at once as well, which is faster but
/// makes the audio of that chunk depend on the number of pieces.
pub fn synthesize_chunks(
    voice: &SiriVoice,
    chunks: &[Vec<String>],
    rate: f32,
    pitch: f32,
    seed: u64,
    temp: f32,
    trim: bool,
    verbose: bool,
    threads: usize,
    split: bool,
) -> Result<Vec<i16>, String> {
    let n = chunks.len();
    let make = |ci: usize, verbose: bool| {
        voice.synthesize_chunk(&chunks[ci], rate, pitch, seed.wrapping_add(ci as u64), temp, trim, verbose)
    };
    let per_chunk: Vec<Result<Vec<i16>, String>> = if threads > 1 && (n > 1 || split) {
        let started = Instant::now();
        // 1. the Mel spectrogram of every chunk, which tells how long each one is
        let mels = run_jobs(n, threads, |ci| {
            voice
                .phone_ids(&chunks[ci])
                .and_then(|ids| voice.predict_mel(&ids, rate, pitch))
        });
        let mels: Vec<(Vec<f32>, usize, Vec<i32>, Vec<usize>)> = mels.into_iter().collect::<Result<_, _>>()?;
        // 2. the vocoder: one piece per chunk, or with `split` as many per chunk as keep
        //    all threads busy
        const MIN_PIECE: usize = 60; // frames; a shorter piece costs more in warm-up than it saves
        let pieces: Vec<usize> = mels
            .iter()
            .map(|m| if split { (threads / n).max(1).min(m.1 / MIN_PIECE) } else { 1 }.max(1))
            .collect();
        let made = run_jobs(n, threads, |ci| {
            voice.vocode_mel_split(&mels[ci].0, mels[ci].1, seed.wrapping_add(ci as u64), temp, trim, pieces[ci])
        });
        if verbose {
            let pieces: usize = pieces.iter().sum();
            eprintln!(
                "Synthesized {} chunks on {} threads in {:.0}ms{}",
                n,
                threads.min(n),
                started.elapsed().as_secs_f64() * 1000.0,
                if pieces > n { format!(", the vocoder in {} pieces", pieces) } else { String::new() }
            );
        }
        made.into_iter().map(Ok).collect()
    } else {
        (0..n)
            .map(|ci| {
                if verbose {
                    eprintln!("Synthesizing chunk {}/{}:", ci + 1, n);
                }
                make(ci, verbose)
            })
            .collect()
    };

    let mut all_pcm: Vec<i16> = Vec::new();
    for (ci, pcm) in per_chunk.into_iter().enumerate() {
        if ci > 0 {
            all_pcm.resize(all_pcm.len() + pause_after(&chunks[ci - 1]), 0);
        }
        all_pcm.extend_from_slice(&pcm?);
    }
    Ok(all_pcm)
}

/// Phoneme chunks -> PCM handed to `emit` sentence by sentence, each as soon as it is made,
/// with the silence of `synthesize_chunks` in front of every sentence but the first.
/// The sentences are made on `threads` threads and leave in the order of the text; a
/// sentence is never cut, so the audio is the one `synthesize_chunks` returns, only on the
/// way instead of all at once.  `emit` refusing (`Err`) stops the work.
pub fn stream_chunks(
    voice: &SiriVoice,
    chunks: &[Vec<String>],
    rate: f32,
    pitch: f32,
    seed: u64,
    temp: f32,
    trim: bool,
    threads: usize,
    emit: &mut dyn FnMut(&[i16]) -> Result<(), String>,
) -> Result<(), String> {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex};

    let n = chunks.len();
    let make = |ci: usize| {
        voice.synthesize_chunk(&chunks[ci], rate, pitch, seed.wrapping_add(ci as u64), temp, trim, false)
    };
    let pause = |ci: usize| vec![0i16; pause_after(&chunks[ci])];
    if threads > 1 && n > 1 {
        // worker w takes the next sentence nobody has taken; the caller sends them in order
        let next = AtomicUsize::new(0);
        let stop = AtomicBool::new(false);
        let done: Mutex<Vec<Option<Result<Vec<i16>, String>>>> = Mutex::new((0..n).map(|_| None).collect());
        let ready = Condvar::new();
        std::thread::scope(|scope| -> Result<(), String> {
            for _ in 0..threads.min(n) {
                scope.spawn(|| loop {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                    let ci = next.fetch_add(1, Ordering::Relaxed);
                    if ci >= n {
                        return;
                    }
                    let made = catch_unwind(AssertUnwindSafe(|| make(ci)))
                        .unwrap_or_else(|_| Err("synthesis panicked; see the server log".to_string()));
                    done.lock().unwrap()[ci] = Some(made);
                    ready.notify_all();
                });
            }
            let mut first = true;
            let mut refused = Ok(());
            for ci in 0..n {
                let mut guard = done.lock().unwrap();
                while guard[ci].is_none() {
                    guard = ready.wait(guard).unwrap();
                }
                match guard[ci].take().unwrap() {
                    Ok(pcm) => {
                        if refused.is_ok() {
                            if !first {
                                refused = emit(&pause(ci - 1));
                            }
                            if refused.is_ok() {
                                refused = emit(&pcm);
                            }
                        }
                    }
                    Err(e) => {
                        if refused.is_ok() {
                            refused = Err(e);
                        }
                    }
                }
                first = false;
            }
            stop.store(true, Ordering::Relaxed);
            refused
        })
    } else {
        let mut first = true;
        for ci in 0..n {
            let pcm = make(ci)?;
            if !first {
                emit(&pause(ci - 1))?;
            }
            first = false;
            emit(&pcm)?;
        }
        Ok(())
    }
}

