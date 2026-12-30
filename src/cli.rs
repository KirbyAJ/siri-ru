//! The command line: the options, and what `siri-ru` does with them.

use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::time::Instant;

fn print_usage() {
    const USAGE: &[&str] = &[
        "siri-ru - Russian TTS in pure Rust: Apple's Siri neural voice (FastSpeech2 + WaveRNN)",
        "",
        "          USAGE:",
        "  siri-ru [OPTIONS] <text...>",
        "  echo \"Привет, мир\" | siri-ru [OPTIONS]",
        "  siri-ru --bind <host> [--port <port>]            # speech server, see below",
        "",
        "          FILES:",
        "  The voice is Siri's Russian voice (Yelena), in `assets/` next to the executable or in",
        "  the working directory, with the stress files and hard-e-ru.txt; README.md says what",
        "  is in there.",
        "",
        "          OPTIONS:",
        "  -o, --output <path>   Output WAV file, 24 kHz 16-bit mono PCM (default: result.wav)",
        "  -i, --input-file <path>",
        "                        Read input text from file instead of command-line args",
        "  --rate <f32>          Speech rate multiplier (default: 1.0)",
        "  --pitch <f32>         Pitch scale multiplier (default: 1.0)",
        "  --phonemes            Input is raw space-separated phoneme symbols of the voice",
        "  --seed <u64>          Deterministic RNG seed for WaveRNN sampling (default: 42)",
        "  --threads <N>         Threads to synthesize the sentences of a text on (default: one",
        "                        per CPU).  Every sentence is vocoded independently, so the",
        "                        audio is the same as on one thread",
        "  --split                Also vocode a long sentence in several pieces at once.  Faster",
        "                        when a text has fewer sentences than threads, but the joins are",
        "                        cross-faded and the audio is then not reproducible sample for sample",
        "  --temp <f32>          WaveRNN sampling temperature (default: 1.0; 0 = greedy)",
        "  --frames              Dry run: only print predicted phoneme durations (no audio)",
        "  --no-trim             Keep the leading/trailing pause the acoustic model predicts",
        "                        (by default silent edge frames are trimmed, as Apple's TTS does)",
        "",
        "          OPENAI-COMPATIBLE SPEECH SERVER:",
        "  --bind <HOST>         Serve instead of speak.  No default: the server only runs when",
        "                        this is given (e.g. --bind 0.0.0.0).  The voice is loaded once",
        "                        and every request is spoken with it:",
        "                          POST /v1/audio/speech",
        "                          {\"model\": \"tts-1\", \"input\": \"Привет, как дела?\",",
        "                           \"voice\": \"alloy\", \"speed\": 1.0,",
        "                           \"response_format\": \"aac\"}",
        "                        \"model\" and \"voice\" are ignored: the `voice` directory speaks.",
        "                        \"speed\" (0.25..4.0) overrides --rate.",
        "                        \"response_format\" is mp3 (the default) | aac | wav | pcm.",
        "                        \"stream\": true sends the audio sentence by sentence, as",
        "                        each is made (mp3, aac, pcm); otherwise the whole file comes.",
        "                        The Authorization header is accepted and ignored.",
        "  --port <PORT>         Server port (default: 9001)",
        "",
        "  -v, --verbose         Print phonemes, durations, tensor shapes, and timing",
        "  -h, --help            Show this help message",
        "  --debug-io <encoder|decoder>",
        "                        Developer aid: read binary tensors from stdin, write them to",
        "                        stdout (for cross-checks against Apple's own runtime)",
        "",
        "          TEXT:",
        "  A line break reads as a space, as Apple's `say` reads it: a sentence ends at '.', '!'",
        "  or '?' only.  Russian stress comes from stress-ru-overrides.txt, which is yours to",
        "  edit, and then from stress-ru.txt (3.2 million word forms, see README.md), both next",
        "  to the executable or in the working directory; without the latter only suffix rules",
        "  guess.  Mark exceptions yourself with '+' after the stressed vowel (молоко+) or",
        "  with U+0301; ё is always stressed.  The е of words like моде́ль and се́кс is said as э",
        "  (модэль, сэкс), as listed in hard-e-ru.txt, which is yours to edit as well; in other",
        "  words the consonant before е is soft.  The е of надежный, пошел, поет, written by",
        "  language models where ё belongs, is said as ё: the stress dictionary tells which е",
        "  that is, and e-to-yo-ru-overrides.txt, yours to edit too, keeps the words that",
        "  stay as written (все, осел) and forces the words and stems the rule misses.",
        "  Digits are read as Russian numerals; words in",
        "  Latin letters are said in English with a Russian accent (Привет Hello), except",
        "  names Russians have their own word for (iPhone -> айфон, Windows -> виндовс).",
        "",
        "          EXAMPLES:",
        "  siri-ru \"Привет, мир!\"                     # Russian (Yelena)",
        "  siri-ru -o privet.wav \"Как дела?\"",
        "",
        "  siri-ru --bind 0.0.0.0      # TTS server on port 9001",
        "  curl localhost:9001/v1/audio/speech -H \"Content-Type: application/json\" \\",
        "       -d '{\"model\":\"tts-1\",\"input\":\"Привет\",\"voice\":\"alloy\",\\",
        "            \"response_format\":\"aac\"}' --output reply.aac",
    ];
    eprintln!("{}", USAGE.join("\n"));
}

/// Threads to synthesize the sentences of a text on: one per CPU, as the operating system
/// counts them.
fn default_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

pub fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut out_path = PathBuf::from("result.wav");
    let mut input_file: Option<PathBuf> = None;
    let mut rate = 1.0f32;
    let mut pitch = 1.0f32;
    let mut raw_phonemes = false;
    let mut seed = 42u64;
    let mut temp = 1.0f32;
    let mut verbose = false;
    let mut trim = true;
    let mut dry_run = false;
    let mut debug_io: Option<String> = None;
    // Server mode is off unless --bind is given; --port only matters then.
    let mut bind: Option<String> = None;
    let mut port: u16 = 9001;
    let mut threads: usize = default_threads();
    let mut split: bool = false;
    let mut text_parts: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "-o" | "--output" => {
                i += 1;
                out_path = PathBuf::from(args.get(i).ok_or("Missing value for -o")?);
            }
            "-i" | "--input-file" => {
                i += 1;
                input_file = Some(PathBuf::from(args.get(i).ok_or("Missing value for -i")?));
            }
            "--rate" => {
                i += 1;
                rate = args
                    .get(i)
                    .ok_or("Missing value for --rate")?
                    .parse()
                    .map_err(|_| "Invalid float for --rate")?;
            }
            "--pitch" => {
                i += 1;
                pitch = args
                    .get(i)
                    .ok_or("Missing value for --pitch")?
                    .parse()
                    .map_err(|_| "Invalid float for --pitch")?;
            }
            "--seed" => {
                i += 1;
                seed = args
                    .get(i)
                    .ok_or("Missing value for --seed")?
                    .parse()
                    .map_err(|_| "Invalid integer for --seed")?;
            }
            "--temp" => {
                i += 1;
                temp = args
                    .get(i)
                    .ok_or("Missing value for --temp")?
                    .parse()
                    .map_err(|_| "Invalid float for --temp")?;
            }
            "--split" => split = true,
            "--phonemes" => raw_phonemes = true,
            "--frames" => dry_run = true,
            "--no-trim" => trim = false,
            "--bind" => {
                i += 1;
                bind = Some(args.get(i).ok_or("Missing value for --bind")?.to_string());
            }
            "--port" => {
                i += 1;
                port = args
                    .get(i)
                    .ok_or("Missing value for --port")?
                    .parse()
                    .map_err(|_| "Invalid port for --port (expected 1-65535)")?;
            }
            "--threads" => {
                i += 1;
                threads = args
                    .get(i)
                    .ok_or("Missing value for --threads")?
                    .parse::<usize>()
                    .ok()
                    .filter(|n| *n >= 1)
                    .ok_or("Invalid thread count for --threads (expected 1 or more)")?;
            }
            "--debug-io" => {
                i += 1;
                debug_io = Some(args.get(i).ok_or("Missing value for --debug-io")?.to_string());
            }
            "-v" | "--verbose" => verbose = true,
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(format!("Unknown option '{}'. Use --help for usage.", other));
            }
            word => text_parts.push(word.to_string()),
        }
        i += 1;
    }

    let text = if bind.is_some() {
        // The server reads its text from requests, never from the command line or stdin.
        if !text_parts.is_empty() || input_file.is_some() {
            return Err("--bind starts the speech server: it takes no text and no -i/--input-file.".to_string());
        }
        if dry_run || debug_io.is_some() {
            return Err("--frames and --debug-io cannot be combined with --bind.".to_string());
        }
        String::new()
    } else if let Some(path) = input_file {
        fs::read_to_string(&path).map_err(|e| format!("Failed to read {:?}: {}", path, e))?
    } else if !text_parts.is_empty() {
        text_parts.join(" ")
    } else if debug_io.is_some() {
        // --debug-io consumes raw binary from stdin later on
        String::new()
    } else {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("Failed reading stdin: {}", e))?;
        buf
    };

    let text = text.trim();
    if text.is_empty() && debug_io.is_none() && bind.is_none() {
        print_usage();
        return Err("No input text provided".to_string());
    }

    let voice_dir = crate::assets::voice_dir()?;

    let t_load = Instant::now();
    let voice = crate::voice::SiriVoice::load(&voice_dir)?;
    let (overrides, overrides_n) = crate::stress_dict::load_overrides()?;
    let (hard_e, hard_e_n) = crate::hard_e::load()?;
    let (e_yo, e_yo_n) = crate::e_to_yo::load()?;
    if verbose {
        eprintln!(
            "Loaded Siri voice '{}' from {:?} in {:.1}ms ({} phoneme symbols, Espresso FastSpeech2-256)",
            voice.name,
            voice_dir,
            t_load.elapsed().as_secs_f64() * 1000.0,
            voice.phone_map.len()
        );
        eprintln!("Loaded {} stress overrides from {}", overrides_n, overrides.display());
        eprintln!("Loaded {} words in which е is said as э from {}", hard_e_n, hard_e.display());
        eprintln!("Loaded {} е-as-ё words and stems from {}", e_yo_n, e_yo.display());
    }
    if verbose {
        match crate::stress_dict::loaded() {
            Some((path, forms)) => eprintln!("Loaded the stress dictionary ({} word forms) from {:?}", forms, path),
            None => eprintln!("No stress dictionary ({}): suffix rules only", crate::stress_dict::FILE_NAME),
        }
    }
    if let Some(host) = bind {
        // Server mode: the voice stays loaded and every request is spoken with it.
        return crate::server::serve(crate::server::Server {
            voice,
            host,
            port,
            threads,
            split,
            rate,
            pitch,
            seed,
            temp,
            trim,
            verbose,
        });
    }
    if let Some(mode) = debug_io.clone() {
        // Binary tensor I/O for runtime cross-checks (see --help, "developer" section).
        use std::io::Read as _;
        let mut bytes = Vec::new();
        io::stdin()
            .read_to_end(&mut bytes)
            .map_err(|e| format!("Failed reading stdin: {}", e))?;
        let rd_u32 = |b: &[u8]| -> Result<u32, String> {
            let arr: [u8; 4] = b.try_into().map_err(|_| "Truncated debug input".to_string())?;
            Ok(u32::from_le_bytes(arr))
        };
        let fs2 = &voice.fs2;
        match mode.as_str() {
            "decoder" => {
                let t = rd_u32(bytes.get(0..4).ok_or("Truncated debug input")?)? as usize;
                let need = 4 + t * 256 * 4;
                if bytes.len() < need {
                    return Err(format!("Debug decoder input too short: {} < {}", bytes.len(), need));
                }
                let input: Vec<f32> = bytes[4..need]
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let out = fs2.debug_decoder(&input, t);
                let mut buf = Vec::with_capacity(4 + out.len() * 4);
                buf.extend_from_slice(&(t as u32).to_le_bytes());
                for v in out {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                io::stdout()
                    .write_all(&buf)
                    .map_err(|e| format!("Failed writing debug output: {}", e))?;
                return Ok(());
            }
            "encoder" => {
                let l = rd_u32(bytes.get(0..4).ok_or("Truncated debug input")?)? as usize;
                let need = 4 + l * 4;
                if bytes.len() < need {
                    return Err(format!("Debug encoder input too short: {} < {}", bytes.len(), need));
                }
                let ids: Vec<i32> = bytes[4..need]
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let (align, total, dec_in, dec_in_len) = fs2.debug_encode(&ids, rate, pitch)?;
                let mel = fs2.debug_decoder(&dec_in, dec_in_len);
                let mut w = Vec::new();
                let put_u32 = |w: &mut Vec<u8>, v: u32| w.extend_from_slice(&v.to_le_bytes());
                let put_i32 = |w: &mut Vec<u8>, v: i32| w.extend_from_slice(&v.to_le_bytes());
                put_u32(&mut w, align.len() as u32);
                for &a in &align {
                    put_i32(&mut w, a);
                }
                put_u32(&mut w, total as u32);
                put_u32(&mut w, dec_in_len as u32);
                for &v in &dec_in {
                    w.extend_from_slice(&v.to_le_bytes());
                }
                for &v in &mel {
                    w.extend_from_slice(&v.to_le_bytes());
                }
                io::stdout()
                    .write_all(&w)
                    .map_err(|e| format!("Failed writing debug output: {}", e))?;
                return Ok(());
            }
            other => return Err(format!("--debug-io expects encoder or decoder, not '{}'", other)),
        }
    }

    let chunks = crate::voice::text_to_chunks(&voice, text, raw_phonemes)?;

    if chunks.is_empty() {
        return Err("Input text produced no speakable phonemes".to_string());
    }

    if dry_run {
        // Phoneme/duration inspection without vocoding
        for (ci, chunk) in chunks.iter().enumerate() {
            let mut ids = Vec::with_capacity(chunk.len());
            for p in chunk {
                ids.push(*voice.phone_map.get(p).ok_or_else(|| format!("Phoneme '{}' not in phone_map", p))?);
            }
            let (_mel, dec_len, align) = voice.fs2.infer(&ids, rate, pitch)?;
            let mut durs = Vec::with_capacity(align.len());
            let mut prev = 0;
            for &a in &align {
                durs.push(a - prev);
                prev = a;
            }
            eprintln!(
                "chunk {}/{} ({} phones): {}\n  durations (10ms frames): {:?}\n  total frames: {} ({} ms)",
                ci + 1,
                chunks.len(),
                chunk.len(),
                chunk.join(" "),
                durs,
                dec_len,
                dec_len * 10
            );
        }
        return Ok(());
    }

    let all_pcm =
        crate::voice::synthesize_chunks(&voice, &chunks, rate, pitch, seed, temp, trim, verbose, threads, split)?;

    crate::wav::write_pcm16_mono(&out_path, 24000, &all_pcm)?;
    eprintln!(
        "Wrote {:?} ({:.2}s, {} samples @ 24000 Hz 16-bit mono PCM, voice: {})",
        out_path,
        all_pcm.len() as f64 / 24000.0,
        all_pcm.len(),
        voice.name
    );
    Ok(())
}
