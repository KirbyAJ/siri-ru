//! The OpenAI-compatible speech server (`siri-ru --bind HOST`).

// ============================================================================
// OpenAI-compatible speech server
//   siri-ru --bind 0.0.0.0 [--port 9001]
//   POST /v1/audio/speech  {"model": "tts-1", "input": "...", "voice": "alloy",
//                           "speed": 1.0, "response_format": "aac"}
// `model` and `voice` are ignored: the server speaks with the one voice (`voice/`) it
// was started with.  `response_format` picks mp3 (OpenAI's default) | aac | wav | pcm.
// Plain std::net: a thread per connection.  Synthesis only reads the voice, so requests are
// synthesized concurrently, the sentences of each on `--threads` threads.
// ============================================================================

use super::voice::SiriVoice;
use super::wav;
use serde_json::{json, Value};
use std::io::{self, BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const SAMPLE_RATE: u32 = 24000;
const MP3_BITRATE_KBPS: u32 = 64;
const AAC_BITRATE_BPS: u32 = 64_000;
/// OpenAI's own limit on the `input` string.
const MAX_INPUT_CHARS: usize = 4096;
const MAX_BODY_BYTES: usize = 1 << 20;
const MAX_HEADER_BYTES: usize = 64 * 1024;
/// Connections handled at the same time; beyond that clients get an immediate 503.
const MAX_CONNECTIONS: usize = 128;
/// One read timeout covers an idle keep-alive connection and a slow sender alike.
const READ_TIMEOUT: Duration = Duration::from_secs(30);
const WRITE_TIMEOUT: Duration = Duration::from_secs(120);
const PARSE_ERROR: &str = "We could not parse the JSON body of your request.";

/// What `run()` learned from the command line that the server needs.
pub struct Server {
    pub voice: SiriVoice,
    pub host: String,
    pub port: u16,
    pub threads: usize,
    pub split: bool,
    pub rate: f32,
    pub pitch: f32,
    pub seed: u64,
    pub temp: f32,
    pub trim: bool,
    pub verbose: bool,
}

/// The `response_format` values the server can produce.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Format {
    Mp3,
    Aac,
    Wav,
    Pcm,
}

impl Format {
    const NAMES: &'static str = "'mp3', 'aac', 'wav' and 'pcm'";

    fn parse(name: &str) -> Option<Format> {
        match name.trim().to_ascii_lowercase().as_str() {
            "mp3" => Some(Format::Mp3),
            "aac" => Some(Format::Aac),
            "wav" => Some(Format::Wav),
            "pcm" => Some(Format::Pcm),
            _ => None,
        }
    }

    fn content_type(self) -> &'static str {
        match self {
            Format::Mp3 => "audio/mpeg",
            Format::Aac => "audio/aac",
            Format::Wav => "audio/wav",
            Format::Pcm => "audio/pcm",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Format::Mp3 => "mp3",
            Format::Aac => "aac",
            Format::Wav => "wav",
            Format::Pcm => "pcm",
        }
    }
}

/// Shared by every connection thread; only read while synthesizing.
struct State {
    voice: SiriVoice,
    threads: usize,
    split: bool,
    rate: f32,
    pitch: f32,
    seed: u64,
    temp: f32,
    trim: bool,
    verbose: bool,
    /// When the server was started, reported by /v1/models.
    started: u64,
    connections: AtomicUsize,
}

struct Request {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    keep_alive: bool,
    /// Chunked responses exist since HTTP/1.1.
    chunked_ok: bool,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }
}

struct Response {
    status: u16,
    content_type: &'static str,
    body: Vec<u8>,
    /// `Allow` header, for 405s.
    allow: Option<&'static str>,
    /// What the access log says about this response: the audio format, or the error.
    note: String,
}

/// An error in OpenAI's wire format: `{"error": {"message": ..., "type": ...}}`.
struct ApiError {
    status: u16,
    message: String,
    param: Option<&'static str>,
}

impl ApiError {
    fn new(status: u16, message: String, param: Option<&'static str>) -> ApiError {
        ApiError { status, message, param }
    }

    fn bad(param: Option<&'static str>, message: String) -> ApiError {
        ApiError::new(400, message, param)
    }

    fn internal(message: String) -> ApiError {
        ApiError::new(500, message, None)
    }

    fn to_response(&self) -> Response {
        let kind = if self.status >= 500 { "server_error" } else { "invalid_request_error" };
        let body = json!({
            "error": {
                "message": self.message,
                "type": kind,
                "param": self.param,
                "code": null,
            }
        })
        .to_string();
        Response::json(self.status, body, format!("error: {}", self.message))
    }
}

impl Response {
    fn json(status: u16, body: String, note: impl Into<String>) -> Response {
        Response {
            status,
            content_type: "application/json",
            body: body.into_bytes(),
            allow: None,
            note: note.into(),
        }
    }

    fn error(status: u16, message: String) -> Response {
        ApiError::new(status, message, None).to_response()
    }
}

/// Accepts connections until the process is stopped; only startup errors return.
pub fn serve(cfg: Server) -> Result<(), String> {
    let listener = TcpListener::bind((cfg.host.as_str(), cfg.port))
        .map_err(|e| format!("Cannot listen on {}:{}: {}", cfg.host, cfg.port, e))?;
    let local = listener
        .local_addr()
        .map_err(|e| format!("Cannot determine the listening address: {}", e))?;
    let voice_name = cfg.voice.name.clone();
    let state = Arc::new(State {
        voice: cfg.voice,
        threads: cfg.threads,
        split: cfg.split,
        rate: cfg.rate,
        pitch: cfg.pitch,
        seed: cfg.seed,
        temp: cfg.temp,
        trim: cfg.trim,
        verbose: cfg.verbose,
        started: unix_now(),
        connections: AtomicUsize::new(0),
    });

    eprintln!(
        "siri-ru {} server: http://{}:{}  (voice: {})",
        env!("CARGO_PKG_VERSION"),
        local.ip(),
        local.port(),
        voice_name
    );
    eprintln!(
        "  POST /v1/audio/speech   {{\"model\":\"tts-1\",\"input\":\"...\",\"voice\":\"alloy\",\"response_format\":\"mp3|aac|wav|pcm\"}}"
    );
    eprintln!("  GET  /v1/models");
    eprintln!("  \"stream\": true sends the audio sentence by sentence (mp3, aac, pcm).");
    match super::stress_dict::loaded() {
        Some((path, forms)) => eprintln!("  stress dictionary: {} word forms from {}", forms, path.display()),
        None => eprintln!(
            "  stress dictionary: {} not found - only the overrides and suffix rules, and the rules are often wrong (see README.md)",
            super::stress_dict::FILE_NAME
        ),
    }
    match super::stress_dict::load_overrides() {
        Ok((path, words)) => eprintln!("  stress overrides: {} words from {}", words, path.display()),
        Err(e) => return Err(e),
    }
    match super::hard_e::load() {
        Ok((path, words)) => eprintln!("  е said as э: {} entries from {}", words, path.display()),
        Err(e) => return Err(e),
    }
    match super::e_to_yo::load() {
        Ok((path, entries)) => eprintln!("  е said as ё: {} entries from {}", entries, path.display()),
        Err(e) => return Err(e),
    }
    eprintln!("  \"model\" and \"voice\" in the request are ignored, as is the Authorization header. Ctrl+C stops the server.");

    for stream in listener.incoming() {
        let stream = match stream {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Accept failed: {}", e);
                continue;
            }
        };
        if state.connections.fetch_add(1, Ordering::SeqCst) >= MAX_CONNECTIONS {
            state.connections.fetch_sub(1, Ordering::SeqCst);
            let mut stream = stream;
            let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
            let busy = ApiError::new(503, "The server is handling too many connections.".to_string(), None);
            let _ = write_response(&mut stream, &busy.to_response(), false);
            continue;
        }
        let task = Arc::clone(&state);
        let spawned = std::thread::Builder::new()
            .name("siri-ru-conn".to_string())
            // The inference stack does better with headroom than with the 2 MiB default.
            .stack_size(16 << 20)
            .spawn(move || {
                handle_connection(stream, &task);
                task.connections.fetch_sub(1, Ordering::SeqCst);
            });
        if let Err(e) = spawned {
            // The thread never ran, so the closure's bookkeeping has to be done here.
            state.connections.fetch_sub(1, Ordering::SeqCst);
            eprintln!("Cannot start a connection thread: {}", e);
        }
    }
    Ok(())
}

/// Serves keep-alive requests on one connection until the client goes away.
fn handle_connection(stream: TcpStream, state: &State) {
    let peer = stream
        .peer_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| "client".to_string());
    let mut writer = match stream.try_clone() {
        Ok(w) => w,
        Err(e) => {
            eprintln!("Cannot use the connection from {}: {}", peer, e);
            return;
        }
    };
    let _ = writer.set_read_timeout(Some(READ_TIMEOUT));
    let _ = writer.set_write_timeout(Some(WRITE_TIMEOUT));
    let _ = writer.set_nodelay(true);
    let mut reader = BufReader::new(stream);

    loop {
        let req = match read_request(&mut reader, &mut writer) {
            Ok(Some(req)) => req,
            // Closed while idle between two requests: the normal end of a keep-alive connection.
            Ok(None) => return,
            Err(e) => match e.kind() {
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => return,
                io::ErrorKind::FileTooLarge => {
                    let body = ApiError::new(413, e.to_string(), None).to_response();
                    let _ = write_response(&mut writer, &body, false);
                    return;
                }
                _ => {
                    eprintln!("[{}] {} sent a malformed request: {}", utc_now(), peer, e);
                    let body = ApiError::new(400, "Could not read the HTTP request.".to_string(), None);
                    let _ = write_response(&mut writer, &body.to_response(), false);
                    return;
                }
            },
        };
        let started = Instant::now();
        let keep_alive = req.keep_alive;
        let (status, bytes, note, complete) = match route(state, &req) {
            Outcome::Fixed(resp) => {
                let (status, bytes) = (resp.status, resp.body.len());
                // A write only fails when the client hung up; not worth a log line.
                let complete = write_response(&mut writer, &resp, keep_alive).is_ok();
                (status, bytes, resp.note, complete)
            }
            Outcome::Stream(plan) => {
                let (status, bytes, note, clean) = stream_response(&mut writer, state, &plan);
                (status, bytes, note, clean)
            }
        };
        log_request(&peer, &req, status, bytes, &note, started.elapsed());
        if !complete || !keep_alive {
            return;
        }
    }
}

enum Outcome {
    /// A response that is complete once made.
    Fixed(Response),
    /// Audio that goes out sentence by sentence while it is made.
    Stream(StreamPlan),
}

fn route(state: &State, req: &Request) -> Outcome {
    // Without the query string and a trailing slash, so `/v1/audio/speech?x=1` works too.
    let mut path = req.path.split('?').next().unwrap_or("").trim_end_matches('/').to_string();
    if path.is_empty() {
        path.push('/');
    }
    match (req.method.as_str(), path.as_str()) {
        ("POST", "/v1/audio/speech") => speech(state, req),
        ("GET", "/v1/models") => Outcome::Fixed(Response::json(200, models_json(state), "model list")),
        (_, "/v1/audio/speech") => Outcome::Fixed(method_not_allowed(&req.method, "POST")),
        (_, "/v1/models") => Outcome::Fixed(method_not_allowed(&req.method, "GET")),
        _ => Outcome::Fixed(Response::error(404, format!("Unknown request URL: {} {}.", req.method, path))),
    }
}

fn method_not_allowed(method: &str, allow: &'static str) -> Response {
    let mut resp = Response::error(405, format!("Not allowed to {} on this endpoint; use {}.", method, allow));
    resp.allow = Some(allow);
    resp
}

/// OpenAI clients list models to probe a base URL, so answer with the TTS model names.
fn models_json(state: &State) -> String {
    let entry = |id: &str| {
        json!({"id": id, "object": "model", "created": state.started, "owned_by": "siri-ru"})
    };
    json!({"object": "list", "data": [entry("tts-1"), entry("tts-1-hd")]})
        .to_string()
}

struct Audio {
    format: Format,
    bytes: Vec<u8>,
    input: String,
}

/// What a speech request asked for, once it passed validation.
struct Requested {
    input: String,
    format: Format,
    rate: f32,
    stream: bool,
}

/// A request to stream: what was asked for, and its sentences, checked to be speakable.
struct StreamPlan {
    want: Requested,
    chunks: Vec<Vec<String>>,
}

impl Audio {
    fn into_response(self) -> Response {
        Response {
            status: 200,
            content_type: self.format.content_type(),
            body: self.bytes,
            allow: None,
            note: format!("{} {}", self.format.name(), preview(&self.input)),
        }
    }
}

/// The answer to a synthesis that panicked; the panic itself is in the server log.
fn synthesis_panicked() -> Response {
    ApiError::internal("Speech synthesis failed on this input; see the server log.".to_string()).to_response()
}

/// POST /v1/audio/speech
fn speech(state: &State, req: &Request) -> Outcome {
    // Everything below runs on input from the network: a panic in the front-end or an
    // encoder must cost this one request, not the connection thread.
    let outcome = catch_unwind(AssertUnwindSafe(|| parse_speech(state, &req.body)));
    match outcome {
        Err(_) => Outcome::Fixed(synthesis_panicked()),
        Ok(Err(e)) => Outcome::Fixed(e.to_response()),
        Ok(Ok(want)) => {
            // A stream sends its header before the first sentence, so everything that can
            // be refused is refused first.  wav is never streamed: its length is written
            // in its first bytes.
            if !want.stream || want.format == Format::Wav || !req.chunked_ok {
                let made = catch_unwind(AssertUnwindSafe(|| render_audio(state, &want)));
                return match made {
                    Ok(Ok(audio)) => Outcome::Fixed(audio.into_response()),
                    Ok(Err(e)) => Outcome::Fixed(e.to_response()),
                    Err(_) => Outcome::Fixed(synthesis_panicked()),
                };
            }
            match catch_unwind(AssertUnwindSafe(|| chunks_for(state, &want.input))) {
                Ok(Ok(chunks)) => Outcome::Stream(StreamPlan { want, chunks }),
                Ok(Err(e)) => Outcome::Fixed(e.to_response()),
                Err(_) => Outcome::Fixed(synthesis_panicked()),
            }
        }
    }
}

/// A format fed sentence by sentence: after each sentence the frames that are final, the
/// rest at the end.  pcm has nothing to encode: its bytes are the samples.
enum Encoder {
    Pcm,
    /// The mp3 encoder opens its stream with an Info tag frame whose frame and byte
    /// counts are only known at the end; sent early, they read "192 bytes", and decoders
    /// that trust them (Core Audio) stop right there.  So a stream has no tag: the first
    /// frame is dropped and the duration is left to the decoder to measure.
    Mp3(rusty_mp3::Mp3Encoder, bool),
    Aac(fdk_aac_rs::encoder::Encoder, Vec<u8>),
}

impl Encoder {
    fn new(format: Format) -> Result<Encoder, String> {
        match format {
            Format::Pcm => Ok(Encoder::Pcm),
            Format::Mp3 => {
                Ok(Encoder::Mp3(rusty_mp3::Mp3Encoder::new(rusty_mp3::Mp3EncoderConfig {
                    bitrate_kbps: MP3_BITRATE_KBPS,
                    vbr_quality: None,
                }), false))
            }
            Format::Aac => {
                let mut enc = fdk_aac_rs::encoder::Encoder::builder()
                    .aot(fdk_aac_rs::encoder::Aot::AacLc)
                    .sample_rate(SAMPLE_RATE)
                    .channel_mode(fdk_aac_rs::encoder::ChannelMode::Mono)
                    .bitrate(fdk_aac_rs::encoder::Bitrate::Cbr(AAC_BITRATE_BPS))
                    .transport(fdk_aac_rs::encoder::Transport::Adts)
                    .build()
                    .map_err(|e| format!("AAC setup: {:?}", e))?;
                let out = vec![0u8; enc.info().map_err(|e| format!("AAC setup: {:?}", e))?.max_out_buf_bytes() as usize];
                Ok(Encoder::Aac(enc, out))
            }
            Format::Wav => Err("wav carries its length in its header and cannot be streamed".to_string()),
        }
    }

    /// The samples of the text so far -> the bytes that are final so far.
    fn push(&mut self, pcm: &[i16]) -> Result<Vec<u8>, String> {
        match self {
            Encoder::Pcm => Ok(pcm.iter().flat_map(|s| s.to_le_bytes()).collect()),
            Encoder::Mp3(enc, tag_dropped) => {
                enc.push_pcm_s16(pcm, 1, SAMPLE_RATE).map_err(|e| format!("MP3: {}", e))?;
                mp3_packets(enc, tag_dropped)
            }
            Encoder::Aac(enc, buf) => {
                let mut out = Vec::new();
                let mut input = pcm;
                while !input.is_empty() {
                    let r = enc.encode(input, buf).map_err(|e| format!("AAC encoding: {:?}", e))?;
                    out.extend_from_slice(&buf[..r.out_bytes()]);
                    input = &input[r.in_samples()..];
                }
                Ok(out)
            }
        }
    }

    /// The end of the text -> what the encoder had held back.
    fn finish(&mut self) -> Result<Vec<u8>, String> {
        match self {
            Encoder::Pcm => Ok(Vec::new()),
            Encoder::Mp3(enc, tag_dropped) => {
                enc.finish();
                mp3_packets(enc, tag_dropped)
            }
            Encoder::Aac(enc, buf) => {
                let mut out = Vec::new();
                loop {
                    match enc.flush(buf) {
                        Ok(r) => out.extend_from_slice(&buf[..r.out_bytes()]),
                        Err(fdk_aac_rs::encoder::EncoderError::EncodeEof) => break, // every frame is out
                        Err(e) => return Err(format!("AAC encoding: {:?}", e)),
                    }
                }
                Ok(out)
            }
        }
    }
}

/// The mp3 frames that are ready, leaving out the Info tag frame (the very first packet).
fn mp3_packets(enc: &mut rusty_mp3::Mp3Encoder, tag_dropped: &mut bool) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        match enc.next_packet() {
            Ok(packet) => {
                if *tag_dropped {
                    out.extend_from_slice(&packet);
                } else {
                    *tag_dropped = true;
                }
            }
            // before `finish()`: a whole frame is still missing; after it: nothing is left
            Err(rusty_mp3::Error::Again) | Err(rusty_mp3::Error::Eof) => break,
            Err(e) => return Err(format!("MP3: {}", e)),
        }
    }
    Ok(out)
}

/// One piece of a chunked response.  An empty piece would end the body, so none is written.
fn write_chunk(w: &mut TcpStream, bytes: &[u8]) -> io::Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    write!(w, "{:x}\r\n", bytes.len())?;
    w.write_all(bytes)?;
    w.write_all(b"\r\n")
}

/// Whether the peer has closed its end of the connection, without waiting for it.
fn client_gone(w: &TcpStream) -> bool {
    let _ = w.set_nonblocking(true);
    let mut probe = [0u8; 1];
    let state = w.peek(&mut probe);
    let _ = w.set_nonblocking(false);
    // 0 bytes at hand is the end of the stream; an error other than "nothing yet" too
    matches!(state, Ok(0)) || (state.is_err() && state.unwrap_err().kind() != io::ErrorKind::WouldBlock)
}

/// Sends the audio of a request sentence by sentence, each as soon as it is made, in a
/// chunked response.  Returns the status for the log, the bytes sent, the note, and
/// whether the response ended cleanly: a cut stream is not terminated and the connection
/// is closed, so that the client cannot take a part of the text for the whole.
fn stream_response(w: &mut TcpStream, state: &State, plan: &StreamPlan) -> (u16, usize, String, bool) {
    let mut sent = 0usize;
    let mut encoder = match Encoder::new(plan.want.format) {
        Ok(encoder) => encoder,
        // nothing has been sent yet: a plain error is still possible
        Err(e) => {
            let resp = ApiError::internal(format!("Audio encoding failed: {}", e)).to_response();
            let complete = write_response(w, &resp, true).is_ok();
            return (resp.status, resp.body.len(), resp.note, complete);
        }
    };
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n",
        plan.want.format.content_type()
    );
    if w.write_all(head.as_bytes()).is_err() {
        return (200, 0, "stream: the client was gone before the first sentence".to_string(), false);
    }
    let mut send = |w: &mut TcpStream, bytes: &[u8]| -> Result<(), String> {
        write_chunk(w, bytes).map_err(|e| format!("the client stopped reading ({})", e))?;
        sent += bytes.len();
        // A closed socket still takes a write or two: look, so that no sentence is made
        // for a client that is gone.
        if client_gone(w) {
            return Err("the client closed the connection".to_string());
        }
        Ok(())
    };
    let made = catch_unwind(AssertUnwindSafe(|| {
        let Requested { rate, .. } = &plan.want;
        super::voice::stream_chunks(
            &state.voice,
            &plan.chunks,
            *rate,
            state.pitch,
            state.seed,
            state.temp,
            state.trim,
            state.threads,
            &mut |pcm| {
                let bytes = encoder.push(pcm)?;
                send(w, &bytes)
            },
        )
        .and_then(|_| send(w, &encoder.finish()?))
    }));
    let (status, note, clean) = match made {
        Ok(Ok(())) => (200, format!("{} streamed, {}", plan.want.format.name(), preview(&plan.want.input)), true),
        Ok(Err(e)) => (500, format!("stream cut after {}: {}", byte_size(sent), e), false),
        Err(_) => (
            500,
            format!("stream cut after {}: synthesis panicked; see the server log", byte_size(sent)),
            false,
        ),
    };
    // the empty last chunk ends the body
    let clean = clean && w.write_all(b"0\r\n\r\n").is_ok();
    (status, sent, note, clean)
}

/// Request body -> what was asked for.
fn parse_speech(state: &State, body: &[u8]) -> Result<Requested, ApiError> {
    // serde_json is the front door: it takes untrusted bytes, caps the nesting depth
    // and never panics on malformed input.
    let root: Value = serde_json::from_slice(body).map_err(|_| ApiError::bad(None, PARSE_ERROR.to_string()))?;
    // An optional field set to null counts as not sent, which is how lenient clients spell it.
    let field = |name: &str| root.get(name).filter(|v| !v.is_null());

    let input = match field("input") {
        Some(Value::String(s)) => s.as_str(),
        Some(_) => {
            return Err(ApiError::bad(
                Some("input"),
                "Invalid type for 'input': expected a string.".to_string(),
            ))
        }
        None => return Err(ApiError::bad(Some("input"), "Missing required parameter: 'input'.".to_string())),
    };
    let length = input.chars().count();
    if length > MAX_INPUT_CHARS {
        return Err(ApiError::bad(
            Some("input"),
            format!(
                "Invalid 'input': string too long. Expected a string with maximum length {}, but got a string with length {} instead.",
                MAX_INPUT_CHARS, length
            ),
        ));
    }
    let input = input.trim();
    if input.is_empty() {
        return Err(ApiError::bad(
            Some("input"),
            "Invalid 'input': empty string. Expected a string with at least 1 character.".to_string(),
        ));
    }

    let format = match field("response_format") {
        None => Format::Mp3,
        Some(Value::String(s)) => Format::parse(s).ok_or_else(|| {
            ApiError::bad(
                Some("response_format"),
                format!("Invalid value: '{}'. Supported values are: {}.", s.trim(), Format::NAMES),
            )
        })?,
        Some(_) => {
            return Err(ApiError::bad(
                Some("response_format"),
                "Invalid type for 'response_format': expected a string.".to_string(),
            ))
        }
    };

    // `speed` is OpenAI's rate multiplier; without it the --rate of the command line applies.
    let rate = match field("speed") {
        None => state.rate,
        Some(v) => match v.as_f64() {
            Some(speed) if (0.25..=4.0).contains(&speed) => speed as f32,
            Some(_) => {
                return Err(ApiError::bad(Some("speed"), "Invalid 'speed': must be between 0.25 and 4.".to_string()))
            }
            None => {
                return Err(ApiError::bad(Some("speed"), "Invalid type for 'speed': expected a number.".to_string()))
            }
        },
    };

    // `stream`: the audio goes out sentence by sentence (mp3, aac and pcm).
    let stream = match field("stream") {
        None => false,
        Some(Value::Bool(wanted)) => *wanted,
        Some(_) => {
            return Err(ApiError::bad(
                Some("stream"),
                "Invalid type for 'stream': expected a boolean.".to_string(),
            ))
        }
    };
    Ok(Requested { input: input.to_string(), format, rate, stream })
}

/// What was asked for -> the audio in the requested format, all at once.
fn render_audio(state: &State, want: &Requested) -> Result<Audio, ApiError> {
    let Requested { input, format, rate, stream: _ } = want;
    let pcm = render_pcm(&state.voice, &chunks_for(state, input)?, state, *rate)?;

    let encoder_error = |e: String| ApiError::internal(format!("Audio encoding failed: {}", e));
    let bytes = match format {
        Format::Wav => wav::encode_pcm16_mono(SAMPLE_RATE, &pcm).map_err(encoder_error)?,
        // OpenAI's pcm: "24kHz 16-bit signed, low-endian, mono", which is exactly the engine's output.
        Format::Pcm => pcm.iter().flat_map(|s| s.to_le_bytes()).collect(),
        Format::Mp3 => super::mp3::encode_pcm16_mono(&pcm, SAMPLE_RATE, MP3_BITRATE_KBPS).map_err(encoder_error)?,
        Format::Aac => super::aac::encode_pcm16_mono(&pcm, SAMPLE_RATE, AAC_BITRATE_BPS).map_err(encoder_error)?,
    };
    Ok(Audio { format: *format, bytes, input: input.to_string() })
}

/// The sentences of a text, with request-shaped refusals.
fn chunks_for(state: &State, text: &str) -> Result<Vec<Vec<String>>, ApiError> {
    let chunks = super::voice::text_to_chunks(&state.voice, text, false)
        .map_err(|e| ApiError::internal(format!("Speech synthesis failed: {}", e)))?;
    if chunks.is_empty() {
        return Err(ApiError::bad(Some("input"), "Input text produced no speakable phonemes.".to_string()));
    }
    Ok(chunks)
}

/// Sentences -> PCM with the loaded voice.
fn render_pcm(voice: &SiriVoice, chunks: &[Vec<String>], state: &State, rate: f32) -> Result<Vec<i16>, ApiError> {
    let failed = |e: String| ApiError::internal(format!("Speech synthesis failed: {}", e));
    super::voice::synthesize_chunks(
        voice,
        chunks,
        rate,
        state.pitch,
        state.seed,
        state.temp,
        state.trim,
        state.verbose,
        state.threads,
        state.split,
    )
    .map_err(failed)
}

// ---------------------------------------------------------------- HTTP ---

/// One request, headers and body.  `Ok(None)` = the peer closed the connection
/// before sending anything.  Errors are `FileTooLarge` for an oversized body.
fn read_request(reader: &mut impl BufRead, writer: &mut TcpStream) -> io::Result<Option<Request>> {
    // RFC 7230 3.5: ignore an empty line sent ahead of the request line (some clients do).
    let mut blanks = 0;
    let line = loop {
        let line = match read_line(reader, MAX_HEADER_BYTES)? {
            Some(line) => line,
            None => return Ok(None),
        };
        if blanks < 8 && line.iter().all(|b| b.is_ascii_whitespace()) {
            blanks += 1;
            continue;
        }
        break line;
    };
    let text = String::from_utf8_lossy(&line);
    let line = trim_eol(&text);
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let path = parts.next().unwrap_or_default().to_string();
    let version = parts.next().unwrap_or("HTTP/1.0");
    if method.is_empty() || path.is_empty() {
        return Err(invalid("Malformed request line"));
    }
    let mut req = Request {
        method,
        path,
        headers: Vec::new(),
        body: Vec::new(),
        keep_alive: version != "HTTP/1.0", // HTTP/1.1 keeps the connection alive unless told not to
        chunked_ok: version != "HTTP/1.0",
    };

    let mut total = line.len();
    loop {
        let header = match read_line(reader, MAX_HEADER_BYTES)? {
            Some(header) => header,
            None => return Err(eof("EOF in the headers")),
        };
        total += header.len();
        if total > MAX_HEADER_BYTES {
            return Err(invalid("The request headers are too large"));
        }
        let text = String::from_utf8_lossy(&header);
        let header = trim_eol(&text);
        if header.is_empty() {
            break;
        }
        if let Some((name, value)) = header.split_once(':') {
            req.headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
        }
    }
    if let Some(c) = req.header("connection").map(str::to_ascii_lowercase) {
        req.keep_alive = if version == "HTTP/1.0" { c.contains("keep-alive") } else { !c.contains("close") };
    }

    let chunked = req
        .header("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);
    let length = match req.header("content-length") {
        Some(v) => Some(v.trim().parse::<usize>().map_err(|_| invalid("Bad Content-Length"))?),
        None => None,
    };
    if length.map_or(false, |n| n > MAX_BODY_BYTES) {
        // Refused before the body: a client that announced `Expect: 100-continue` then
        // never sends it.
        return Err(io::Error::new(io::ErrorKind::FileTooLarge, "The request body is too large."));
    }
    // curl waits for this before sending a body of more than 1 KB.
    if req.header("expect").map(|v| v.to_ascii_lowercase().contains("100-continue")).unwrap_or(false) {
        writer.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }
    if chunked {
        read_chunked(reader, &mut req.body, MAX_BODY_BYTES)?;
    } else if let Some(n) = length {
        req.body.resize(n, 0);
        reader.read_exact(&mut req.body)?;
    }
    Ok(Some(req))
}

/// One `\n`-terminated line of at most `limit` bytes.
fn read_line(reader: &mut impl BufRead, limit: usize) -> io::Result<Option<Vec<u8>>> {
    let mut line = Vec::new();
    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            return if line.is_empty() { Ok(None) } else { Err(eof("EOF in the request")) };
        }
        let n = buf.iter().position(|&b| b == b'\n').map_or(buf.len(), |p| p + 1);
        line.extend_from_slice(&buf[..n]);
        reader.consume(n);
        if line.last() == Some(&b'\n') {
            return Ok(Some(line));
        }
        if line.len() > limit {
            return Err(invalid("A request line is too long"));
        }
    }
}

/// A `Transfer-Encoding: chunked` body, which Go and async clients send when they do
/// not know the length up front.
fn read_chunked(reader: &mut impl BufRead, body: &mut Vec<u8>, limit: usize) -> io::Result<()> {
    loop {
        let line = read_line(reader, 1024)?.ok_or_else(|| eof("EOF in the chunked body"))?;
        // The size line may carry chunk extensions after a `;`.
        let size = String::from_utf8_lossy(&line);
        let size = size.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size, 16).map_err(|_| invalid("Bad chunk size"))?;
        if size == 0 {
            // Trailer headers, if any, end with an empty line.
            while !read_line(reader, 1024)?
                .ok_or_else(|| eof("EOF in the chunked body"))?
                .iter()
                .all(|b| b.is_ascii_whitespace())
            {}
            return Ok(());
        }
        if body.len() + size > limit {
            return Err(io::Error::new(io::ErrorKind::FileTooLarge, "The request body is too large."));
        }
        let start = body.len();
        body.resize(start + size, 0);
        reader.read_exact(&mut body[start..])?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf)?;
        if &crlf != b"\r\n" {
            return Err(invalid("A chunk is not followed by CRLF"));
        }
    }
}

fn write_response(w: &mut TcpStream, resp: &Response, keep_alive: bool) -> io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: {}\r\n",
        resp.status,
        reason(resp.status),
        resp.content_type,
        resp.body.len(),
        if keep_alive { "keep-alive" } else { "close" }
    );
    if let Some(allow) = resp.allow {
        head.push_str("Allow: ");
        head.push_str(allow);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    w.write_all(head.as_bytes())?;
    w.write_all(&resp.body)?;
    w.flush()
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Content Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "",
    }
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn eof(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::UnexpectedEof, message)
}

fn trim_eol(s: &str) -> &str {
    s.trim_end_matches(['\r', '\n'])
}

// --------------------------------------------------------------- output ---

fn log_request(peer: &str, req: &Request, status: u16, bytes: usize, note: &str, took: Duration) {
    eprintln!(
        "[{}] {} {} {} -> {} ({}, {:.2}s) {}",
        utc_now(),
        peer,
        printable(&req.method),
        printable(&req.path),
        status,
        byte_size(bytes),
        took.as_secs_f64(),
        printable(note)
    );
}

/// Control characters become `?`.  The method, the path and error notes reach the log
/// straight from the wire, and must not be able to forge log lines or drive the terminal.
fn printable(s: &str) -> String {
    s.chars().map(|c| if c.is_control() { '?' } else { c }).collect()
}

/// The spoken text for the log: one line, at most `LEN` characters.
fn preview(s: &str) -> String {
    const LEN: usize = 60;
    let mut out = String::new();
    for c in s.chars() {
        if out.chars().count() == LEN {
            out.push_str("...");
            break;
        }
        out.push(if c.is_control() { ' ' } else { c });
    }
    format!("\"{}\"", out)
}

fn byte_size(bytes: usize) -> String {
    if bytes >= 1 << 20 {
        format!("{:.1} MB", bytes as f64 / (1u64 << 20) as f64)
    } else if bytes >= 1 << 10 {
        format!("{:.1} kB", bytes as f64 / (1u64 << 10) as f64)
    } else {
        format!("{} bytes", bytes)
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// `YYYY-MM-DD HH:MM:SS` in UTC for the log.  std has no calendar, hence the
/// civil-from-days arithmetic.
fn utc_now() -> String {
    let secs = unix_now();
    let days = (secs / 86400) as i64;
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    if month <= 2 {
        year += 1;
    }
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02} UTC",
        year,
        month,
        day,
        (secs % 86400) / 3600,
        (secs % 3600) / 60,
        secs % 60
    )
}
