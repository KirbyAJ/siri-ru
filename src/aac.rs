//! AAC-LC in ADTS for the speech server.



use fdk_aac_rs::encoder::{Aot, Bitrate, ChannelMode, Encoder, EncoderError, Transport};

/// AAC-LC, CBR, mono, as an ADTS stream: the self-delimiting `.aac` form that
/// players, browsers and FFmpeg all take without a container.
pub fn encode_pcm16_mono(samples: &[i16], sample_rate: u32, bitrate_bps: u32) -> Result<Vec<u8>, String> {
    let mut enc = Encoder::builder()
        .aot(Aot::AacLc)
        .sample_rate(sample_rate)
        .channel_mode(ChannelMode::Mono)
        .bitrate(Bitrate::Cbr(bitrate_bps))
        .transport(Transport::Adts)
        .build()
        .map_err(|e| format!("AAC setup: {:?}", e))?;
    let info = enc.info().map_err(|e| format!("AAC setup: {:?}", e))?;
    let mut buf = vec![0u8; info.max_out_buf_bytes() as usize];
    let mut adts = Vec::new();
    let mut input = samples;
    while !input.is_empty() {
        let r = enc.encode(input, &mut buf).map_err(|e| format!("AAC encoding: {:?}", e))?;
        adts.extend_from_slice(&buf[..r.out_bytes()]);
        input = &input[r.in_samples()..];
    }
    loop {
        match enc.flush(&mut buf) {
            Ok(r) => adts.extend_from_slice(&buf[..r.out_bytes()]),
            Err(EncoderError::EncodeEof) => break, // every frame is out
            Err(e) => return Err(format!("AAC encoding: {:?}", e)),
        }
    }
    Ok(adts)
}
