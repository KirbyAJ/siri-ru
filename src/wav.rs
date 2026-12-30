//! RIFF/WAVE, 16-bit mono PCM.

// ============================================================================
// Standard RIFF/WAVE 16-bit mono PCM writer
// ============================================================================

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// 44-byte RIFF/fmt header plus little-endian s16 samples: a whole WAV file in
/// memory, which is what the server returns for `response_format: "wav"`.
pub fn encode_pcm16_mono(sample_rate: u32, samples: &[i16]) -> Result<Vec<u8>, String> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32.checked_add(data_bytes).ok_or("WAV file too large")?;
    let byte_rate = sample_rate * 2;

    let mut w = Vec::with_capacity(44 + samples.len() * 2);
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&riff_size.to_le_bytes());
    w.extend_from_slice(b"WAVE");
    w.extend_from_slice(b"fmt ");
    w.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    w.extend_from_slice(&1u16.to_le_bytes()); // AudioFormat = PCM
    w.extend_from_slice(&1u16.to_le_bytes()); // NumChannels = 1
    w.extend_from_slice(&sample_rate.to_le_bytes());
    w.extend_from_slice(&byte_rate.to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes()); // BlockAlign
    w.extend_from_slice(&16u16.to_le_bytes()); // BitsPerSample
    w.extend_from_slice(b"data");
    w.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        w.extend_from_slice(&s.to_le_bytes());
    }
    Ok(w)
}

pub fn write_pcm16_mono(path: &Path, sample_rate: u32, samples: &[i16]) -> Result<(), String> {
    let bytes = encode_pcm16_mono(sample_rate, samples)?;
    let file = File::create(path)
        .map_err(|e| format!("Failed to create output WAV {:?}: {}", path, e))?;
    let mut w = BufWriter::new(file);

    let mut err = |e: std::io::Error| format!("Failed writing WAV {:?}: {}", path, e);
    w.write_all(&bytes).map_err(&mut err)?;
    w.flush().map_err(&mut err)?;
    Ok(())
}
