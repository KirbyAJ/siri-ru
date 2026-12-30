//! The OpenAI-compatible speech server, as `siri-ru --bind` starts it.
//!
//!     cargo run --release --example server -- 0.0.0.0 9001
//!     curl localhost:9001/v1/audio/speech -H "Content-Type: application/json" \
//!          -d '{"model":"tts-1","input":"Привет","voice":"alloy","response_format":"aac"}' --output reply.aac

use siri_ru::{assets, server, voice::SiriVoice};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (host, port) = match args.as_slice() {
        [host, port] => (host.clone(), port.parse().expect("the port is a number")),
        _ => ("127.0.0.1".to_string(), 9001),
    };
    let voice = SiriVoice::load(&assets::voice_dir().expect("assets/voice")).expect("the voice loads");
    let spoken = server::serve(server::Server {
        voice,
        host,
        port,
        threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        split: false,
        rate: 1.0,
        pitch: 1.0,
        seed: 42,
        temp: 1.0,
        trim: true,
        verbose: false,
    });
    if let Err(e) = spoken {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }
}
