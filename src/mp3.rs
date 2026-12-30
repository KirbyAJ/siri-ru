//! MPEG Layer III for the speech server.

// ============================================================================
// Compressed audio for the server's mp3 / aac response formats (pure-Rust crates)
// ============================================================================

use rusty_mp3::{Mp3Encoder, Mp3EncoderConfig};

/// MPEG Layer III, CBR, mono.  At 24 kHz this is MPEG-2 (576 samples per frame); the
/// stream opens with a LAME-style Info tag so players skip the codec delay.
pub fn encode_pcm16_mono(samples: &[i16], sample_rate: u32, bitrate_kbps: u32) -> Result<Vec<u8>, String> {
    let mut enc = Mp3Encoder::new(Mp3EncoderConfig { bitrate_kbps, vbr_quality: None });
    enc.push_pcm_s16(samples, 1, sample_rate).map_err(|e| format!("MP3: {}", e))?;
    enc.finish();
    let mut out = Vec::new();
    loop {
        match enc.next_packet() {
            Ok(packet) => out.extend_from_slice(&packet),
            // After `finish()` an error only means "nothing (yet) left to drain".
            Err(_) => break,
        }
    }
    Ok(out)
}
