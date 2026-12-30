//! The `siri-ru` binary.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const BIN: &str = env!("CARGO_BIN_EXE_siri-ru");

fn repo(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel)
}

/// The binary run in a directory with these arguments.
fn siri_ru(dir: &Path, args: &[&str]) -> Output {
    Command::new(BIN).args(args).current_dir(dir).output().expect("the binary runs")
}

fn said(output: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr))
}

#[test]
fn help_is_printed_and_exits_well() {
    for arg in ["-h", "--help"] {
        let out = siri_ru(&repo("."), &[arg]);
        assert!(out.status.success(), "{}", said(&out));
        let text = said(&out);
        for expected in ["USAGE:", "--bind <HOST>", "--port <PORT>", "assets/", "stress-ru-overrides.txt"] {
            assert!(text.contains(expected), "--help does not mention {}", expected);
        }
    }
}

#[test]
fn the_voice_options_are_gone() {
    for arg in ["--voice", "--lang", "-f"] {
        let out = siri_ru(&repo("."), &[arg, "female", "Привет"]);
        assert!(!out.status.success(), "{} is still accepted", arg);
        assert!(said(&out).contains(&format!("Unknown option '{}'", arg)), "{}", said(&out));
    }
}

#[test]
fn frames_print_the_durations_and_make_no_audio() {
    // a short text: the acoustic model has to run for this, which is slow in a debug build
    let out = siri_ru(&repo("."), &["--frames", "Златая цепь на дубе том."]);
    assert!(out.status.success(), "{}", said(&out));
    let text = said(&out);
    assert!(text.contains("chunk 1/1 (25 phones): z l ^ t a I # c E P # n ^ # d u B $ # t o m # . ~"), "{}", text);
    assert!(text.contains("durations (10ms frames): ["), "{}", text);
    assert!(text.contains("total frames:"), "{}", text);
}

#[test]
fn a_missing_hard_e_list_is_an_error() {
    // the list comes with siri-ru, like the stress overrides: an assets directory without
    // it is not complete (the voice is linked, it is the same files)
    let dir = std::env::temp_dir().join(format!("siri-ru-no-hard-e-{}", std::process::id()));
    let assets = dir.join("assets");
    std::fs::create_dir_all(&assets).expect("an assets directory");
    std::os::unix::fs::symlink(repo("assets/voice"), assets.join("voice")).expect("the voice, linked");
    std::fs::copy(repo("assets/stress-ru-overrides.txt"), assets.join("stress-ru-overrides.txt")).expect("the overrides, copied");
    let out = siri_ru(&dir, &["--frames", "Привет"]);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(!out.status.success(), "{}", said(&out));
    assert!(said(&out).contains("hard-e-ru.txt is missing from the assets"), "{}", said(&out));
}

#[test]
fn a_missing_assets_directory_is_an_error() {
    let empty = std::env::temp_dir().join(format!("siri-ru-empty-{}", std::process::id()));
    std::fs::create_dir_all(&empty).expect("an empty directory");
    let out = siri_ru(&empty, &["--frames", "Привет"]);
    let _ = std::fs::remove_dir_all(&empty);
    assert!(!out.status.success());
    assert!(said(&out).contains("assets directory not found"), "{}", said(&out));
}

#[cfg(not(debug_assertions))]
mod renders {
    use super::*;

    #[test]
    fn a_text_becomes_a_wav_file() {
        let out = siri_ru(&repo("."), &["--seed", "7", "-o", "target/cli-test.wav", "Привет, мир!"]);
        assert!(out.status.success(), "{}", said(&out));
        assert!(said(&out).contains("Wrote \"target/cli-test.wav\" (0.78s, 18720 samples"), "{}", said(&out));
        let bytes = std::fs::read(repo("target/cli-test.wav")).expect("the WAV file");
        assert_eq!(&bytes[..4], b"RIFF", "a RIFF file");
        assert_eq!(&bytes[24..28], &24000u32.to_le_bytes(), "24 kHz");
    }

    #[test]
    fn the_server_speaks() {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::process::Stdio;
        let mut server = Command::new(BIN)
            .args(["--bind", "127.0.0.1", "--port", "0"])
            .current_dir(repo("."))
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        // port 0: the operating system picks a free one, so that tests never collide; the
        // banner on stderr says which
        let mut banner = String::new();
        // the reader has to outlive the server: dropping it would close its stderr, and a
        // server that cannot write its log loses the connection it is serving
        let mut log = BufReader::new(server.stderr.take().expect("stderr"));
        log.read_line(&mut banner).expect("the banner");
        let port: u16 = banner
            .split("127.0.0.1:")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|port| port.parse().ok())
            .unwrap_or_else(|| panic!("no port in the banner: {}", banner.trim()));

        let request = |head: &str, body: &str| -> Vec<u8> {
            let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).expect("the server listens");
            let text = format!("{}\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", head, body.len(), body);
            stream.write_all(text.as_bytes()).expect("the request goes out");
            let mut response = Vec::new();
            stream.read_to_end(&mut response).expect("the response comes back");
            response
        };
        let models = request("GET /v1/models HTTP/1.1", "");
        let speech = request(
            "POST /v1/audio/speech HTTP/1.1",
            r#"{"model":"tts-1","input":"Привет, мир!","voice":"alloy","response_format":"wav"}"#,
        );
        let _ = server.kill();
        let _ = server.wait();

        let models = String::from_utf8_lossy(&models);
        assert!(models.starts_with("HTTP/1.1 200 OK"), "{}", models.lines().next().unwrap_or(""));
        assert!(models.contains("\"tts-1\"") && models.contains("\"owned_by\":\"siri-ru\""), "{}", models);
        assert!(speech.starts_with(b"HTTP/1.1 200 OK\r\n"), "{}", String::from_utf8_lossy(&speech[..40]));
        assert!(speech.starts_with(b"HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\n"), "{}", String::from_utf8_lossy(&speech[..60]));
        let riff = speech.windows(4).position(|w| w == b"RIFF").expect("a WAV file in the response");
        assert_eq!(&speech[riff + 24..riff + 28], &24000u32.to_le_bytes(), "24 kHz");
        let samples = u32::from_le_bytes([speech[riff + 40], speech[riff + 41], speech[riff + 42], speech[riff + 43]]) as usize / 2;
        assert!((18000..20000).contains(&samples), "{} samples: the same phrase as on the command line", samples);
    }
}
