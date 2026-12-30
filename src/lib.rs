//! siri-ru: Russian TTS in pure Rust, running Apple's Siri voice for Russian (Yelena)
//! with zero Apple APIs: the Espresso FastSpeech2 + Subscale-2 WaveRNN assets of the
//! voice (`.espresso.net` + `.espresso.weights`).  With `--bind HOST` the `siri-ru`
//! binary becomes an OpenAI-compatible speech server (`POST /v1/audio/speech`); its
//! mp3/aac response formats and its request parsing come from three pure-Rust crates,
//! everything else is dependency-free.
//!
//! The library in a few calls: [`assets::voice_dir`] says where the voice is,
//! [`SiriVoice::load`] reads it, [`text_to_chunks`] turns text into its phonemes and
//! [`synthesize_chunks`] into 24 kHz mono PCM, which [`wav::encode_pcm16_mono`] turns into
//! a WAV file.  [`server::serve`] is the speech server and [`cli::run`] the command line.
//!
//! Architecture, Apple's SiriTTS / Gryphon pipeline of an Espresso voice:
//!   Text -> Russian normalization & G2P (the voice's ru-RU phonemes; a word in Latin
//!           letters takes its phonemes from the English front-end)
//!        -> FastSpeech2 Encoder (embedding, Conv1D + BatchNorm + positional encoding,
//!           4x Transformer + ConvFFN, duration/pitch/energy variance adaptors,
//!           length regulator)
//!        -> FastSpeech2 Decoder (12x dilated Conv1D + ReLU -> 80-band Mel)
//!        -> Subscale-2 WaveRNN Vocoder (linear mel projection + sparse 448-unit GRU +
//!           dual 224->224->256 postnet, a coarse/fine sample pair per step)
//!        -> Signal Postprocessing (inverse 8-bit u-law mu=255 + 0.86 IIR de-emphasis)
//!        -> 24 kHz 16-bit mono PCM WAV

pub mod assets;
mod aac;
pub mod cli;
pub mod e_to_yo;
pub mod espresso;
pub mod fp16;
pub mod g2p_en;
pub mod g2p_ru;
pub mod hard_e;
pub mod mini_json;
mod mp3;
pub mod server;
pub mod stress_dict;
pub mod voice;
pub mod wav;

pub use voice::{stream_chunks, synthesize_chunks, text_to_chunks, SiriVoice};
