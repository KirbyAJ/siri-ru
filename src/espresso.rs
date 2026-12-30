//! The engine: Apple's Espresso FastSpeech2 acoustic model and Subscale-2 WaveRNN vocoder, run from the
//! voice's `.espresso.net` graphs and `.espresso.weights` without Apple's frameworks.

// ============================================================================
// Espresso FastSpeech2 + Subscale-2 WaveRNN Engine (for Russian Yelena/Aleksei
// and any other Apple Siri Espresso Neural voices — 100% pure cross-platform Rust)
// ============================================================================

use super::fp16;
use super::mini_json::{self, JsonVal};
use std::collections::HashMap;
use std::convert::TryInto;
use std::fs;
use std::path::Path;

pub struct EspressoWeights {
    data: Vec<u8>,
    entries: HashMap<usize, (usize, usize)>, // blob_id -> (offset, size)
}

impl EspressoWeights {
    pub fn load(path: &Path) -> Result<Self, String> {
        let data = fs::read(path)
            .map_err(|e| format!("Failed to read Espresso weights {:?}: {}", path, e))?;
        if data.len() < 8 {
            return Err(format!("Espresso weights {:?} too small", path));
        }
        let n = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
        let hdr_end = 8 + n * 16;
        if data.len() < hdr_end {
            return Err(format!("Truncated Espresso weights header in {:?}", path));
        }
        let mut entries = HashMap::with_capacity(n);
        let mut pos = hdr_end;
        for i in 0..n {
            let off = 8 + i * 16;
            let bid = u64::from_le_bytes(data[off..off + 8].try_into().unwrap()) as usize;
            let sz = u64::from_le_bytes(data[off + 8..off + 16].try_into().unwrap()) as usize;
            entries.insert(bid, (pos, sz));
            pos += sz;
        }
        Ok(Self { data, entries })
    }

    pub fn read_f16(&self, bid: usize) -> Result<Vec<f32>, String> {
        let &(off, sz) = self
            .entries
            .get(&bid)
            .ok_or_else(|| format!("Missing Espresso blob {}", bid))?;
        let bytes = &self.data[off..off + sz];
        let mut out = Vec::with_capacity(sz / 2);
        for ch in bytes.chunks_exact(2) {
            out.push(fp16::to_f32(u16::from_le_bytes([ch[0], ch[1]])));
        }
        Ok(out)
    }

    pub fn read_f32(&self, bid: usize) -> Result<Vec<f32>, String> {
        let &(off, sz) = self
            .entries
            .get(&bid)
            .ok_or_else(|| format!("Missing Espresso blob {}", bid))?;
        let bytes = &self.data[off..off + sz];
        let mut out = Vec::with_capacity(sz / 4);
        for ch in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
        Ok(out)
    }
}

struct Conv1dLayer {
    c_out: usize,
    c_in: usize,
    k: usize,
    dilation: usize,
    relu: bool,
    weight: Vec<f32>, // [c_out, c_in, k]
    bias: Vec<f32>,   // [c_out]
}

struct LayerNormLayer {
    gamma: Vec<f32>,
    beta: Vec<f32>,
    eps: f32,
}

struct TransformerBlock {
    w_q: Vec<f32>, // [2*d_head, d_model]
    w_k: Vec<f32>,
    w_v: Vec<f32>,
    scale: f32,
    w_o: Vec<f32>, // [d_model, 2*d_head]
    b_o: Vec<f32>, // [d_model]
    ln1: LayerNormLayer,
    ffn1: Conv1dLayer,
    ffn2: Conv1dLayer,
    ln2: LayerNormLayer,
}

struct VarianceAdaptor {
    conv1: Conv1dLayer,
    ln1: LayerNormLayer,
    conv2: Conv1dLayer,
    ln2: LayerNormLayer,
    w_dense: Vec<f32>, // [d_model]
    b_dense: f32,
}

pub struct EspressoFastSpeech2 {
    vocab_size: usize,
    d_model: usize,
    pad_r: usize,
    tail_pad: usize,
    emb: Vec<f32>, // [d_model, vocab_size] (Espresso inner_product is_lookup=1)
    in_conv: Conv1dLayer,
    bn_mul: Vec<f32>,
    bn_sub: Vec<f32>,
    pos_enc: Vec<f32>, // [256, d_model]
    blocks: Vec<TransformerBlock>,
    va_dur: VarianceAdaptor,
    va_pitch: VarianceAdaptor,
    va_energy: VarianceAdaptor,
    min_dur: f32,
    pitch_log_shift: f32,
    pitch_log_scale: f32,
    energy_shift: f32,
    energy_scale: f32,
    emb_pitch: Vec<f32>,  // [d_model, 256]
    emb_energy: Vec<f32>, // [d_model, 256]
    dec_convs: Vec<Conv1dLayer>,
}

fn load_conv_weights(
    layers: &[JsonVal],
    idx: usize,
    weights: &EspressoWeights,
    relu_default: bool,
) -> Result<Conv1dLayer, String> {
    let l = &layers[idx];
    let c_out = l.get_usize("C").ok_or("conv missing C")?;
    let c_in = l.get_usize("K").ok_or("conv missing K")?;
    let k = l.get_usize("Nx").unwrap_or(1);
    let dilation = l.get_usize("dilation_x").unwrap_or(1);
    let w_bid = l
        .get_usize("blob_weights_f16")
        .ok_or_else(|| format!("conv {} missing blob_weights_f16", idx))?;
    let weight = weights.read_f16(w_bid)?;

    // Bias: either fused `blob_biases` on the conv layer OR a following `BiasAdd/ReadVariableOp` load_constant
    let bias = if l.get_usize("has_biases").unwrap_or(0) == 1 {
        let b_bid = l.get_usize("blob_biases").ok_or("conv missing blob_biases")?;
        weights.read_f32(b_bid)?
    } else {
        // Search nearby layers for matching prefix + "BiasAdd/ReadVariableOp"
        let cname = l.get_str("name").unwrap_or("");
        let prefix = cname.rsplit_once('/').map(|(p, _)| p).unwrap_or(cname);
        let target = format!("{}/BiasAdd/ReadVariableOp", prefix);
        let mut found = None;
        for j in (idx + 1)..layers.len().min(idx + 20) {
            if layers[j].get_str("name") == Some(target.as_str()) {
                if let Some(bid) = layers[j].get_usize("constant_blob") {
                    found = Some(weights.read_f32(bid)?);
                    break;
                }
            }
        }
        found.unwrap_or_else(|| vec![0.0; c_out])
    };

    let fused_relu = l.get("fused_activation_mode").and_then(|v| v.as_i32()) == Some(0)
        || l.get_usize("fused_relu").unwrap_or(0) == 1;
    Ok(Conv1dLayer {
        c_out,
        c_in,
        k,
        dilation,
        relu: fused_relu || relu_default,
        weight,
        bias,
    })
}

fn collect_layernorms(layers: &[JsonVal], weights: &EspressoWeights) -> Result<Vec<LayerNormLayer>, String> {
    // Case 1: fused `instancenorm_1d` layers (yelena, simone)
    let mut out = Vec::new();
    for l in layers {
        if l.get_str("type") == Some("instancenorm_1d") {
            let w = l.get("weights").ok_or("instancenorm_1d missing weights")?;
            let g_bid = w.get_usize("wGamma").ok_or("missing wGamma")?;
            let b_bid = w.get_usize("wBeta").ok_or("missing wBeta")?;
            let eps = l.get_f64("eps").unwrap_or(1e-6) as f32;
            out.push(LayerNormLayer {
                gamma: weights.read_f32(g_bid)?,
                beta: weights.read_f32(b_bid)?,
                eps,
            });
        }
    }
    if !out.is_empty() {
        return Ok(out);
    }
    // Case 2: unfused LayerNorm (`*_gamma` + `*_beta` load_constant pairs, e.g. aleksei)
    let mut gammas: Vec<(String, Vec<f32>)> = Vec::new();
    let mut betas: HashMap<String, Vec<f32>> = HashMap::new();
    for l in layers {
        if l.get_str("type") == Some("load_constant") {
            let nm = l.get_str("name").unwrap_or("");
            if let Some(base) = nm.strip_suffix("_gamma") {
                if let Some(bid) = l.get_usize("constant_blob") {
                    gammas.push((base.to_string(), weights.read_f32(bid)?));
                }
            } else if let Some(base) = nm.strip_suffix("_beta") {
                if let Some(bid) = l.get_usize("constant_blob") {
                    betas.insert(base.to_string(), weights.read_f32(bid)?);
                }
            }
        }
    }
    for (base, gamma) in gammas {
        let beta = betas
            .remove(&base)
            .ok_or_else(|| format!("Missing beta for LayerNorm {}", base))?;
        out.push(LayerNormLayer { gamma, beta, eps: 1e-6 });
    }
    Ok(out)
}

impl EspressoFastSpeech2 {

    pub fn load(fs2_dir: &Path) -> Result<Self, String> {
        let enc_net_s = fs::read_to_string(fs2_dir.join("encoder/model.espresso.net"))
            .map_err(|e| format!("Failed reading encoder net: {}", e))?;
        let enc_json = mini_json::parse(&enc_net_s)?;
        let enc_layers = enc_json
            .get("layers")
            .and_then(|v| v.as_arr())
            .ok_or("encoder missing layers")?;
        let enc_w = EspressoWeights::load(&fs2_dir.join("encoder/model.espresso.weights"))?;

        let pad_r = enc_layers
            .iter()
            .find(|l| l.get_str("type") == Some("general_padding") && l.get_str("bottom") == Some("input"))
            .and_then(|l| l.get_usize("pad_r"))
            .unwrap_or(5);

        // Embedding lookup layers (vocab, pitch, energy)
        let find_ip = |substr: &str| -> Result<&JsonVal, String> {
            enc_layers
                .iter()
                .find(|l| {
                    l.get_str("type") == Some("inner_product")
                        && l.get_str("name").unwrap_or("").contains(substr)
                })
                .ok_or_else(|| format!("Missing inner_product containing '{}'", substr))
        };
        let emb_l = find_ip("embedding/embedding_lookup")?;
        let vocab_size = emb_l.get_usize("nB").ok_or("emb missing nB")?;
        let d_model = emb_l.get_usize("nC").ok_or("emb missing nC")?;
        let emb = enc_w.read_f16(emb_l.get_usize("blob_weights_f16").ok_or("emb missing blob")?)?;

        let emb_pitch_l = find_ip("embedding_1/embedding_lookup")?;
        let emb_pitch = enc_w.read_f16(
            emb_pitch_l
                .get_usize("blob_weights_f16")
                .ok_or("emb_pitch missing blob")?,
        )?;
        let emb_energy_l = find_ip("embedding_2/embedding_lookup")?;
        let emb_energy = enc_w.read_f16(
            emb_energy_l
                .get_usize("blob_weights_f16")
                .ok_or("emb_energy missing blob")?,
        )?;

        // Input conv + batchnorm + pos_enc
        let in_conv_idx = enc_layers
            .iter()
            .position(|l| {
                l.get_str("type") == Some("convolution")
                    && l.get_str("name").unwrap_or("").contains("encoder/conv1d/")
            })
            .ok_or("Missing encoder/conv1d")?;
        let in_conv = load_conv_weights(enc_layers, in_conv_idx, &enc_w, true)?;

        let find_const = |substr: &str| -> Result<Vec<f32>, String> {
            let l = enc_layers
                .iter()
                .find(|l| {
                    l.get_str("type") == Some("load_constant")
                        && l.get_str("name").unwrap_or("").contains(substr)
                })
                .ok_or_else(|| format!("Missing load_constant '{}'", substr))?;
            enc_w.read_f32(l.get_usize("constant_blob").ok_or("missing constant_blob")?)
        };
        let bn_mul = find_const("batchnorm/mul")?;
        let bn_sub = find_const("batchnorm/sub")?;
        let pos_enc = find_const("strided_slice_1/input")?;

        // All LayerNorms in order:
        //   2 per transformer block (8 for 4 blocks) + 6 for variance adaptors (3x layer1, 3x layer2)
        let mut lns = collect_layernorms(enc_layers, &enc_w)?;

        // Collect transformer blocks (`ffn_block`, `ffn_block_1`, ...)
        let mut blocks = Vec::new();
        let mut blk_idx = 0usize;
        loop {
            let bname = if blk_idx == 0 {
                "encoder/ffn_block/".to_string()
            } else {
                format!("encoder/ffn_block_{}/", blk_idx)
            };
            let q_l = enc_layers.iter().find(|l| {
                l.get_str("type") == Some("inner_product")
                    && l.get_str("name").unwrap_or("").contains(&bname)
                    && l.get_str("name").unwrap_or("").ends_with("/MatMul")
            });
            let q_l = match q_l {
                Some(x) => x,
                None => break,
            };
            let k_l = enc_layers
                .iter()
                .find(|l| {
                    l.get_str("type") == Some("inner_product")
                        && l.get_str("name").unwrap_or("").contains(&bname)
                        && l.get_str("name").unwrap_or("").ends_with("/MatMul_1")
                })
                .ok_or("Missing MatMul_1")?;
            let v_l = enc_layers
                .iter()
                .find(|l| {
                    l.get_str("type") == Some("inner_product")
                        && l.get_str("name").unwrap_or("").contains(&bname)
                        && l.get_str("name").unwrap_or("").ends_with("/MatMul_2")
                })
                .ok_or("Missing MatMul_2")?;
            let o_l = enc_layers
                .iter()
                .find(|l| {
                    l.get_str("type") == Some("inner_product")
                        && l.get_str("name").unwrap_or("").contains(&bname)
                        && l.get_str("name").unwrap_or("").ends_with("/add")
                })
                .ok_or("Missing attention output add")?;
            let scale = enc_layers
                .iter()
                .find(|l| {
                    l.get_str("type") == Some("elementwise")
                        && l.get_str("name").unwrap_or("").contains(&bname)
                        && l.get_str("name").unwrap_or("").ends_with("/truediv")
                })
                .and_then(|l| l.get_f64("alpha"))
                .unwrap_or(1.0 / (d_model as f64).sqrt()) as f32;

            let blk_convs: Vec<usize> = enc_layers
                .iter()
                .enumerate()
                .filter(|(_, l)| {
                    l.get_str("type") == Some("convolution")
                        && l.get_str("name").unwrap_or("").contains(&bname)
                })
                .map(|(i, _)| i)
                .collect();
            if blk_convs.len() != 2 {
                return Err(format!("Expected 2 convs in {}, got {}", bname, blk_convs.len()));
            }
            let ffn1 = load_conv_weights(enc_layers, blk_convs[0], &enc_w, true)?;
            let ffn2 = load_conv_weights(enc_layers, blk_convs[1], &enc_w, false)?;

            let ln1 = lns.remove(0);
            let ln2 = lns.remove(0);

            blocks.push(TransformerBlock {
                w_q: enc_w.read_f16(q_l.get_usize("blob_weights_f16").ok_or("missing q")?)?,
                w_k: enc_w.read_f16(k_l.get_usize("blob_weights_f16").ok_or("missing k")?)?,
                w_v: enc_w.read_f16(v_l.get_usize("blob_weights_f16").ok_or("missing v")?)?,
                scale,
                w_o: enc_w.read_f16(o_l.get_usize("blob_weights_f16").ok_or("missing o")?)?,
                b_o: enc_w.read_f32(o_l.get_usize("blob_biases").ok_or("missing o bias")?)?,
                ln1,
                ffn1,
                ffn2,
                ln2,
            });
            blk_idx += 1;
        }

        // Remaining 6 LayerNorms belong to the 3 variance adaptors:
        //   lns[0,1,2] = first conv LN for (dur, pitch, energy)
        //   lns[3,4,5] = second conv LN for (dur, pitch, energy)
        if lns.len() < 6 {
            return Err(format!("Expected 6 variance-adaptor LNs, got {}", lns.len()));
        }
        let va_ln2_e = lns.remove(5);
        let va_ln2_p = lns.remove(4);
        let va_ln2_d = lns.remove(3);
        let va_ln1_e = lns.remove(2);
        let va_ln1_p = lns.remove(1);
        let va_ln1_d = lns.remove(0);

        let build_va = |prefix: &str, ln1: LayerNormLayer, ln2: LayerNormLayer| -> Result<VarianceAdaptor, String> {
            let convs: Vec<usize> = enc_layers
                .iter()
                .enumerate()
                .filter(|(_, l)| {
                    l.get_str("type") == Some("convolution")
                        && l.get_str("name").unwrap_or("").contains(prefix)
                })
                .map(|(i, _)| i)
                .collect();
            if convs.len() != 2 {
                return Err(format!("Expected 2 convs in {}", prefix));
            }
            let conv1 = load_conv_weights(enc_layers, convs[0], &enc_w, true)?;
            let conv2 = load_conv_weights(enc_layers, convs[1], &enc_w, true)?;
            let dense = enc_layers
                .iter()
                .find(|l| {
                    l.get_str("type") == Some("inner_product")
                        && l.get_str("name").unwrap_or("").contains(prefix)
                })
                .ok_or_else(|| format!("Missing dense in {}", prefix))?;
            let w_dense = enc_w.read_f16(
                dense
                    .get_usize("blob_weights_f16")
                    .ok_or("va dense missing blob")?,
            )?;
            let b_dense = enc_layers
                .iter()
                .find(|l| {
                    let nm = l.get_str("name").unwrap_or("");
                    l.get_str("type") == Some("elementwise")
                        && nm.contains(prefix)
                        && nm.contains("/dense")
                        && nm.ends_with("/BiasAdd")
                })
                .and_then(|l| l.get_f64("alpha"))
                .unwrap_or(0.0) as f32;
            Ok(VarianceAdaptor {
                conv1,
                ln1,
                conv2,
                ln2,
                w_dense,
                b_dense,
            })
        };

        let va_dur = build_va("variance_adaptor/", va_ln1_d, va_ln2_d)?;
        let va_pitch = build_va("variance_adaptor_1/", va_ln1_p, va_ln2_p)?;
        let va_energy = build_va("variance_adaptor_2/", va_ln1_e, va_ln2_e)?;

        let min_dur = find_const("Maximum/y").map(|v| v[0]).unwrap_or(0.001);
        let pitch_log_scale = enc_layers
            .iter()
            .find(|l| l.get_str("name").unwrap_or("").ends_with("RealDiv/RealDiv"))
            .and_then(|l| l.get_f64("alpha"))
            .unwrap_or(99.2164688) as f32;
        let energy_scale = enc_layers
            .iter()
            .find(|l| l.get_str("name").unwrap_or("").ends_with("RealDiv_1/RealDiv_1"))
            .and_then(|l| l.get_f64("alpha"))
            .unwrap_or(27.826088) as f32;
        // Pitch shift is the negative scalar (~ -3.689) added right after Log/Log
        let pitch_log_shift = enc_layers
            .iter()
            .find(|l| {
                l.get_str("type") == Some("elementwise")
                    && l.get_i32("operation") == Some(2)
                    && l.get_str("bottom").unwrap_or("").contains("Log/Log")
            })
            .and_then(|l| l.get_f64("alpha"))
            .unwrap_or(-3.6888795) as f32;
        // Energy shift is the small scalar (~ +0.2) with op=2 in AddV2_5 or Sub_1
        let energy_shift = enc_layers
            .iter()
            .find(|l| {
                l.get_str("type") == Some("elementwise")
                    && l.get_i32("operation") == Some(2)
                    && l.get_f64("alpha")
                        .map(|a| a > 0.01 && a < 1.0)
                        .unwrap_or(false)
            })
            .and_then(|l| l.get_f64("alpha"))
            .unwrap_or(0.2) as f32;
        let tail_pad = enc_layers
            .iter()
            .find(|l| {
                l.get_str("type") == Some("elementwise")
                    && l.get_i32("operation") == Some(0)
                    && l.get_str("bottom").unwrap_or("").ends_with("Max/Max")
            })
            .and_then(|l| l.get_usize("alpha"))
            .unwrap_or(40);

        // Load Decoder (13 convolutions: 12 dilated ReLU + 1 linear output)
        let dec_net_s = fs::read_to_string(fs2_dir.join("decoder/model.espresso.net"))
            .map_err(|e| format!("Failed reading decoder net: {}", e))?;
        let dec_json = mini_json::parse(&dec_net_s)?;
        let dec_layers = dec_json
            .get("layers")
            .and_then(|v| v.as_arr())
            .ok_or("decoder missing layers")?;
        let dec_w = EspressoWeights::load(&fs2_dir.join("decoder/model.espresso.weights"))?;

        let conv_indices: Vec<usize> = dec_layers
            .iter()
            .enumerate()
            .filter(|(_, l)| l.get_str("type") == Some("convolution"))
            .map(|(i, _)| i)
            .collect();
        let mut dec_convs = Vec::with_capacity(conv_indices.len());
        for (ci, &li) in conv_indices.iter().enumerate() {
            let is_last = ci + 1 == conv_indices.len();
            dec_convs.push(load_conv_weights(dec_layers, li, &dec_w, !is_last)?);
        }

        Ok(Self {
            vocab_size,
            d_model,
            pad_r,
            tail_pad,
            emb,
            in_conv,
            bn_mul,
            bn_sub,
            pos_enc,
            blocks,
            va_dur,
            va_pitch,
            va_energy,
            min_dur,
            pitch_log_shift,
            pitch_log_scale,
            energy_shift,
            energy_scale,
            emb_pitch,
            emb_energy,
            dec_convs,
        })
    }

    /// Runs Conv1D (same padding, stride=1) on time-major `[T, c_in]` -> `[T, c_out]`.
    fn run_conv1d(x: &[f32], t_len: usize, layer: &Conv1dLayer) -> Vec<f32> {
        let c_in = layer.c_in;
        let c_out = layer.c_out;
        let k = layer.k;
        let d = layer.dilation;
        let eff_k = (k - 1) * d + 1;
        let pad_left = (eff_k - 1) / 2;

        // Transpose input to channel-first `[c_in, T]` for contiguous inner loops
        let mut xc = vec![0.0f32; c_in * t_len];
        for t in 0..t_len {
            let row = &x[t * c_in..(t + 1) * c_in];
            for ic in 0..c_in {
                xc[ic * t_len + t] = row[ic];
            }
        }

        let mut yc = vec![0.0f32; c_out * t_len];
        for oc in 0..c_out {
            let y_oc = &mut yc[oc * t_len..(oc + 1) * t_len];
            y_oc.fill(layer.bias[oc]);
            for ic in 0..c_in {
                let x_ic = &xc[ic * t_len..(ic + 1) * t_len];
                let w_base = (oc * c_in + ic) * k;
                for ki in 0..k {
                    let wv = layer.weight[w_base + ki];
                    if wv == 0.0 {
                        continue;
                    }
                    let shift = (ki * d) as isize - (pad_left as isize);
                    let t0 = (-shift).max(0) as usize;
                    let t1 = ((t_len as isize) - shift).min(t_len as isize).max(0) as usize;
                    if t0 < t1 {
                        let s0 = (t0 as isize + shift) as usize;
                        let cnt = t1 - t0;
                        let src = &x_ic[s0..s0 + cnt];
                        let dst = &mut y_oc[t0..t1];
                        for i in 0..cnt {
                            dst[i] += src[i] * wv;
                        }
                    }
                }
            }
            if layer.relu {
                for v in y_oc.iter_mut() {
                    if *v < 0.0 {
                        *v = 0.0;
                    }
                }
            }
        }

        // Back to time-major `[T, c_out]`
        let mut out = vec![0.0f32; t_len * c_out];
        for oc in 0..c_out {
            let y_oc = &yc[oc * t_len..(oc + 1) * t_len];
            for t in 0..t_len {
                out[t * c_out + oc] = y_oc[t];
            }
        }
        out
    }

    fn run_layernorm(x: &mut [f32], t_len: usize, d: usize, ln: &LayerNormLayer) {
        let inv_d = 1.0 / (d as f32);
        for t in 0..t_len {
            let row = &mut x[t * d..(t + 1) * d];
            let mut mean = 0.0f32;
            for &v in row.iter() {
                mean += v;
            }
            mean *= inv_d;
            let mut var = 0.0f32;
            for &v in row.iter() {
                let diff = v - mean;
                var += diff * diff;
            }
            var *= inv_d;
            let inv_std = 1.0 / (var + ln.eps).sqrt();
            for c in 0..d {
                row[c] = (row[c] - mean) * inv_std * ln.gamma[c] + ln.beta[c];
            }
        }
    }

    fn run_linear(x: &[f32], t_len: usize, in_d: usize, out_d: usize, w: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
        let mut out = vec![0.0f32; t_len * out_d];
        for t in 0..t_len {
            let xr = &x[t * in_d..(t + 1) * in_d];
            let yr = &mut out[t * out_d..(t + 1) * out_d];
            for o in 0..out_d {
                let wr = &w[o * in_d..(o + 1) * in_d];
                let mut acc = bias.map(|b| b[o]).unwrap_or(0.0);
                for i in 0..in_d {
                    acc += xr[i] * wr[i];
                }
                yr[o] = acc;
            }
        }
        out
    }

    fn run_va(x: &[f32], t_len: usize, d: usize, va: &VarianceAdaptor) -> Vec<f32> {
        let mut h = Self::run_conv1d(x, t_len, &va.conv1);
        Self::run_layernorm(&mut h, t_len, d, &va.ln1);
        let mut h2 = Self::run_conv1d(&h, t_len, &va.conv2);
        Self::run_layernorm(&mut h2, t_len, d, &va.ln2);
        let mut out = Vec::with_capacity(t_len);
        for t in 0..t_len {
            let row = &h2[t * d..(t + 1) * d];
            let mut acc = va.b_dense;
            for c in 0..d {
                acc += row[c] * va.w_dense[c];
            }
            out.push(acc);
        }
        out
    }

    /// Runs the Espresso FastSpeech2 Encoder + Decoder, mirroring Apple's
    /// `fastspeech2/{encoder,decoder}/model.espresso.net` graph op-for-op:
    ///
    ///   emb -> Conv1D(k=9)+ReLU -> BN + PosEnc + pad-mask
    ///       -> 4x [ MHA(2 heads x 256) -> mask -> +res -> LN
    ///             -> Conv1D(k=9,1024)+ReLU -> Conv1D(k=1,256) -> +res -> LN ]
    ///       -> mask -> 3x variance adaptor (Conv k=3+ReLU, LN, Conv k=3+ReLU, LN, Dense)
    ///       -> duration: max(ReLU(dense + B), 0.001) * scale (+bias, +variance switch)
    ///       -> pitch:    (ln(F0*s + b + w*mean*(1-s)) - 3.6889) * 99.2165 -> bin
    ///       -> energy:   (E*s + b + w*mean*(1-s) + 0.2) * 27.826      -> bin
    ///       -> + pitch/energy embeddings -> length regulator (+40 zero tail frames)
    ///       -> 12x dilated Conv1D(k=3, d=1..32,1..32)+ReLU -> Conv1D(k=3) -> 80-band Mel
    ///
    /// Returns `(mel [T * 80], num_frames T, alignments [L])`.
    pub fn infer(&self, ids: &[i32], rate: f32, pitch: f32) -> Result<(Vec<f32>, usize, Vec<i32>), String> {
        let (align, total_frames, dec_in, dec_in_len) = self.encode(ids, rate, pitch)?;
        let mel = self.decode(&dec_in, dec_in_len, total_frames);
        Ok((mel, total_frames, align))
    }

    /// Encoder + length regulator. Returns `(align [L], total_frames, decoder_input [(T+tail)*256], decoder_input_len)`.
    fn encode(&self, ids: &[i32], rate: f32, pitch: f32) -> Result<(Vec<i32>, usize, Vec<f32>, usize), String> {
        let l = ids.len();
        let lp = l + self.pad_r;
        let d = self.d_model;
        if lp > 256 {
            return Err(format!(
                "Input length {} exceeds FastSpeech2 positional-encoding limit 256 (split the text)",
                lp
            ));
        }

        // 1. Embedding lookup: Espresso `inner_product is_lookup` weight is [nC, nB] = [d_model, vocab]
        let mut x = vec![0.0f32; lp * d];
        for t in 0..lp {
            let tok = if t < l {
                ids[t].clamp(0, (self.vocab_size as i32) - 1) as usize
            } else {
                0
            };
            for c in 0..d {
                x[t * d + c] = self.emb[c * self.vocab_size + tok];
            }
        }

        // 2. Conv1D(k=9) + ReLU, BatchNorm, positional encoding, padding mask
        x = Self::run_conv1d(&x, lp, &self.in_conv);
        for t in 0..lp {
            let mask = if t < l { 1.0f32 } else { 0.0f32 };
            for c in 0..d {
                let v = x[t * d + c] * self.bn_mul[c] + self.bn_sub[c] + self.pos_enc[t * d + c];
                x[t * d + c] = v * mask;
            }
        }

        // 3. Transformer blocks (2 heads x 256 dims, no score masking; output masked)
        for blk in &self.blocks {
            let q = Self::run_linear(&x, lp, d, 2 * d, &blk.w_q, None);
            let k = Self::run_linear(&x, lp, d, 2 * d, &blk.w_k, None);
            let v = Self::run_linear(&x, lp, d, 2 * d, &blk.w_v, None);

            let mut ctx = vec![0.0f32; lp * 2 * d];
            let mut scores = vec![0.0f32; lp];
            for head in 0..2 {
                let h_off = head * d;
                for i in 0..lp {
                    let qi = &q[i * 2 * d + h_off..i * 2 * d + h_off + d];
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..lp {
                        let kj = &k[j * 2 * d + h_off..j * 2 * d + h_off + d];
                        let mut dot = 0.0f32;
                        for c in 0..d {
                            dot += qi[c] * kj[c];
                        }
                        let sc = dot * blk.scale;
                        scores[j] = sc;
                        if sc > mx {
                            mx = sc;
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in scores.iter_mut() {
                        let e = (*s - mx).exp();
                        *s = e;
                        sum += e;
                    }
                    let inv_s = 1.0 / sum;
                    let dst = &mut ctx[i * 2 * d + h_off..i * 2 * d + h_off + d];
                    for (j, s) in scores.iter().enumerate() {
                        let w = *s * inv_s;
                        let vj = &v[j * 2 * d + h_off..j * 2 * d + h_off + d];
                        for c in 0..d {
                            dst[c] += w * vj[c];
                        }
                    }
                }
            }

            let proj = Self::run_linear(&ctx, lp, 2 * d, d, &blk.w_o, Some(&blk.b_o));
            for t in 0..lp {
                let mask = if t < l { 1.0f32 } else { 0.0f32 };
                for c in 0..d {
                    x[t * d + c] += proj[t * d + c] * mask;
                }
            }
            Self::run_layernorm(&mut x, lp, d, &blk.ln1);

            let ffn1 = Self::run_conv1d(&x, lp, &blk.ffn1);
            let ffn2 = Self::run_conv1d(&ffn1, lp, &blk.ffn2);
            for i in 0..x.len() {
                x[i] += ffn2[i];
            }
            Self::run_layernorm(&mut x, lp, d, &blk.ln2);
        }

        // 4. Mask encoder output before the variance adaptors (tf_op_layer_Mul)
        for t in l..lp {
            for c in 0..d {
                x[t * d + c] = 0.0;
            }
        }

        // 5. Variance adaptors -> duration / pitch(F0 Hz) / energy predictions
        let dense_d = Self::run_va(&x, lp, d, &self.va_dur);
        let dense_p = Self::run_va(&x, lp, d, &self.va_pitch);
        let dense_e = Self::run_va(&x, lp, d, &self.va_energy);

        let s0 = (1.0 / rate.max(0.25)).clamp(0.25, 4.0); // duration scale
        let s1 = pitch.clamp(0.5, 2.0); // pitch scale
        let (b0, w0, b1, w1, b2, w2) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);

        let mut dur = vec![0.0f32; lp];
        let mut p0 = vec![0.0f32; lp];
        let mut e0 = vec![0.0f32; lp];
        let mut mean_d = 0.0f32;
        let mut mean_p = 0.0f32;
        let mut mean_e = 0.0f32;
        for t in 0..lp {
            // `run_va` already adds `b_dense` (the dense/BiasAdd scalar)
            dur[t] = dense_d[t].max(0.0).max(self.min_dur);
            p0[t] = dense_p[t];
            e0[t] = dense_e[t];
            mean_d += dur[t];
            mean_p += p0[t];
            mean_e += e0[t];
        }
        let inv_lp = 1.0 / (lp as f32);
        mean_d *= inv_lp;
        mean_p *= inv_lp;
        mean_e *= inv_lp;

        let mut align = Vec::with_capacity(l);
        let mut cum = 0.0f32;
        let mut p_bin = vec![0usize; l];
        let mut e_bin = vec![0usize; l];
        for t in 0..l {
            let dv = (dur[t] * s0 + b0 + w0 * mean_d * (1.0 - s0)).max(0.0);
            cum += dv;
            align.push(cum as i32);
            let pv = (p0[t] * s1 + b1 + w1 * mean_p * (1.0 - s1)).max(1e-6);
            p_bin[t] = ((((pv.ln() + self.pitch_log_shift) * self.pitch_log_scale) as i32)
                .clamp(0, 255)) as usize;
            let ev = e0[t] * 1.0 + b2 + w2 * mean_e * (1.0 - 1.0) + self.energy_shift;
            e_bin[t] = (((ev * self.energy_scale) as i32).clamp(0, 255)) as usize;
        }
        let total_frames = *align.last().unwrap_or(&0) as usize;
        if total_frames == 0 {
            return Err("Espresso FastSpeech2 predicted 0 mel frames".to_string());
        }

        // 6. Add pitch & energy embeddings (per phoneme position), then length-regulate
        for t in 0..l {
            for c in 0..d {
                x[t * d + c] += self.emb_pitch[c * 256 + p_bin[t]] + self.emb_energy[c * 256 + e_bin[t]];
            }
        }
        let dec_in_len = total_frames + self.tail_pad;
        let mut h = vec![0.0f32; dec_in_len * d];
        let mut prev = 0usize;
        for (t, &a) in align.iter().enumerate() {
            let cur = (a as usize).min(total_frames);
            for f in prev..cur {
                h[f * d..(f + 1) * d].copy_from_slice(&x[t * d..(t + 1) * d]);
            }
            prev = cur;
        }
        Ok((align, total_frames, h, dec_in_len))
    }

    /// Decoder: 12 dilated Conv1D+ReLU and a final Conv1D -> `[total_frames, 80]` Mel.
    fn decode(&self, dec_in: &[f32], dec_in_len: usize, total_frames: usize) -> Vec<f32> {
        let mut h = dec_in.to_vec();
        for conv in &self.dec_convs {
            h = Self::run_conv1d(&h, dec_in_len, conv);
        }
        h.truncate(total_frames * 80);
        h
    }

    /// Developer hook (cross-checking against Apple's Espresso runtime):
    /// runs only the decoder stack on a `[t, 256]` tensor.
    pub fn debug_decoder(&self, input: &[f32], t: usize) -> Vec<f32> {
        self.decode(input, t, t)
    }

    /// Developer hook: encoder + length regulator only.
    /// Returns `(align, total_frames, decoder_input, decoder_input_len)`.
    pub fn debug_encode(&self, ids: &[i32], rate: f32, pitch: f32) -> Result<(Vec<i32>, usize, Vec<f32>, usize), String> {
        self.encode(ids, rate, pitch)
    }
}

struct Rng {
    state: u64,
}
impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }
    #[inline]
    fn next_f32(&mut self) -> f32 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        let bits = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((bits >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

/// Apple "Subscale-2" WaveRNN vocoder for Espresso-format voices
/// (`wavernn_h448_s0.0_fp32.sub2.gumbel.16.espresso.{net,weights}`):
///
///   All `w_f16_t` blobs are stored transposed `[cols, rows]` (`[nB, nC]`).
///   per 240-sample Mel frame:  mel_lin = W_mel^T . mel + b_mel            [1344]
///     (the audio-history slots are cleared at the start of every frame)
///   per step (120 per frame, emits consecutive sample pair [coarse, fine]):
///     I = mel_lin + W_audio[0, :] * prev_fine        (W_audio[1, :] is unused)
///     R = W_state^T . h + b_state                                         [1344]
///     coarse half (units 0..224):   gates ordered [z, r, n]  (Espresso mode 15)
///     coarse = sample(W_c2^T . relu(W_c1^T . h_coarse + b_c1) + b_c2)
///     fine half  (units 224..448):  I2 = I[672..] + coarse_scaled * c_coarse
///     fine   = sample(W_f2^T . relu(W_f1^T . h_fine + b_f1) + b_f2)
///   then inverse 8-bit mu-law (mu=255) + 0.86 de-emphasis IIR
///
/// The feedback convention is the one Apple's `EspressoWaveRNN*Processor` uses (it clears
/// the two sample slots at every frame start and only ever feeds the previous fine
/// sample); verified by teacher-forcing the network on Apple's own audio: 97-99% of the
/// emitted codes are reproduced.
pub struct EspressoWaveRnn {
    w_mel: Vec<f32>,     // [80, 1344]  (w_f16_t)
    b_mel: Vec<f32>,     // [1344]
    w_audio0: Vec<f32>,  // [1344]      (row 0 of [2, 1344] w_f16_t = prev_fine projection)
    w_state: Vec<f32>,   // [448, 1344] (w_f16_t)
    b_state: Vec<f32>,   // [1344]
    w_c1: Vec<f32>,      // [224, 224]  (w_f16_t)
    b_c1: Vec<f32>,      // [224]
    w_c2: Vec<f32>,      // [224, 256]  (w_f16_t)
    b_c2: Vec<f32>,      // [256]
    c_coarse: Vec<f32>,  // [672]
    w_f1: Vec<f32>,      // [224, 224]  (w_f16_t)
    b_f1: Vec<f32>,      // [224]
    w_f2: Vec<f32>,      // [224, 256]  (w_f16_t)
    b_f2: Vec<f32>,      // [256]
}

impl EspressoWaveRnn {
    pub fn load(net_path: &Path, weights_path: &Path) -> Result<Self, String> {
        let net_s = fs::read_to_string(net_path)
            .map_err(|e| format!("Failed reading Espresso WaveRNN net {:?}: {}", net_path, e))?;
        let net = mini_json::parse(&net_s)?;
        let layers = net
            .get("layers")
            .and_then(|v| v.as_arr())
            .ok_or("WaveRNN net missing layers")?;
        let w = EspressoWeights::load(weights_path)?;

        let find_ip = |name: &str| -> Result<&JsonVal, String> {
            layers
                .iter()
                .find(|l| l.get_str("name") == Some(name))
                .ok_or_else(|| format!("WaveRNN missing layer '{}'", name))
        };
        let ip_w = |l: &JsonVal| -> Result<Vec<f32>, String> {
            let bid = l
                .get("weights")
                .and_then(|m| m.get_usize("w_f16_t"))
                .ok_or("WaveRNN inner_product missing w_f16_t")?;
            w.read_f16(bid)
        };
        let ip_b = |l: &JsonVal| -> Result<Vec<f32>, String> {
            let bid = l.get_usize("blob_biases").ok_or("WaveRNN inner_product missing blob_biases")?;
            w.read_f32(bid)
        };

        let ip0 = find_ip("inner_product_0")?;
        let ip1 = find_ip("inner_product_1")?;
        let ip2 = find_ip("inner_product_2")?;
        let ip3 = find_ip("inner_product_3")?;
        let ip4 = find_ip("inner_product_4")?;
        let ip5 = find_ip("inner_product_5")?;
        let ip6 = find_ip("inner_product_6")?;
        let lc0 = find_ip("load_constant_0")?;

        let w_audio = ip_w(ip1)?;
        if w_audio.len() < 1344 {
            return Err(format!("WaveRNN w_audio too short: {}", w_audio.len()));
        }
        if w_audio.len() < 2688 {
            return Err(format!("WaveRNN w_audio too short: {}", w_audio.len()));
        }
        let w_audio0 = w_audio[0..1344].to_vec();

        Ok(Self {
            w_mel: ip_w(ip0)?,
            b_mel: ip_b(ip0)?,
            w_audio0,
            w_state: ip_w(ip2)?,
            b_state: ip_b(ip2)?,
            w_c1: ip_w(ip3)?,
            b_c1: ip_b(ip3)?,
            w_c2: ip_w(ip4)?,
            b_c2: ip_b(ip4)?,
            c_coarse: w.read_f32(lc0.get_usize("constant_blob").ok_or("missing constant_blob")?)?,
            w_f1: ip_w(ip5)?,
            b_f1: ip_b(ip5)?,
            w_f2: ip_w(ip6)?,
            b_f2: ip_b(ip6)?,
        })
    }

    #[inline]
    fn sample_logits(logits: &[f32; 256], rng: &mut Rng, temp: f32) -> usize {
        if temp <= 0.0 {
            let mut best_i = 0;
            let mut best_v = logits[0];
            for i in 1..256 {
                if logits[i] > best_v {
                    best_v = logits[i];
                    best_i = i;
                }
            }
            return best_i;
        }
        let inv_t = 1.0 / temp;
        let mut mx = f32::NEG_INFINITY;
        for &v in logits {
            let s = v * inv_t;
            if s > mx {
                mx = s;
            }
        }
        let mut probs = [0.0f32; 256];
        let mut sum = 0.0f32;
        for i in 0..256 {
            let p = (logits[i] * inv_t - mx).exp();
            probs[i] = p;
            sum += p;
        }
        Self::pick(&probs, sum, rng.next_f32())
    }

    /// The code whose share of the probability carries `u` (0 <= u < 1).  A code without
    /// probability is never taken: for `u` = 0 the bare `u <= cdf` handed out the first
    /// code, however improbable - a full-scale sample in the middle of a pause, heard as a
    /// crack about once in 290 s of audio.
    fn pick(probs: &[f32; 256], sum: f32, u: f32) -> usize {
        // The generator returns multiples of 2^-24; its 0 (once in 2^24 draws) stands for
        // the middle of the interval below its resolution, [0, 2^-24), not for 0 itself.
        let u = if u == 0.0 { 0.5 / 16_777_216.0 } else { u } * sum;
        let mut cdf = 0.0f32;
        let mut last = 0;
        for i in 0..256 {
            if probs[i] > 0.0 {
                last = i;
                cdf += probs[i];
                if u <= cdf {
                    return i;
                }
            }
        }
        last
    }

    /// Computes `out[r] = b[r] + sum_c w[c * rows + r] * x[c]` (`w_f16_t` is `[cols, rows]`).
    #[inline]
    fn matvec_t(w: &[f32], b: &[f32], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
        out[..rows].copy_from_slice(&b[..rows]);
        for c in 0..cols {
            let xc = x[c];
            if xc == 0.0 {
                continue;
            }
            let wc = &w[c * rows..(c + 1) * rows];
            for r in 0..rows {
                out[r] += wc[r] * xc;
            }
        }
    }

    #[inline]
    fn postnet(&self, h: &[f32; 224], w1: &[f32], b1: &[f32], w2: &[f32], b2: &[f32], mid: &mut [f32; 224], logits: &mut [f32; 256]) {
        Self::matvec_t(w1, b1, h, 224, 224, mid);
        for v in mid.iter_mut() {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        Self::matvec_t(w2, b2, mid, 256, 224, logits);
    }

    /// Synthesizes 24 kHz 16-bit mono PCM from `[num_frames, 80]` Mel spectrogram.
    pub fn vocode(&self, mel: &[f32], num_frames: usize, seed: u64, temp: f32) -> Vec<i16> {
        self.vocode_range(mel, 0, 0, num_frames, seed, temp)
    }

    /// The frames `[valid_from, end)` of `vocode`, with the recurrence switched on at `start`
    /// (`start <= valid_from`).  The samples of the warm-up frames `[start, valid_from)` are
    /// computed and thrown away: they only bring the state near the one the sequential pass
    /// has at `valid_from`.  The random numbers are those of the sequential pass at the same
    /// frames, so once the state has converged the output is the sequential one exactly.
    pub fn vocode_range(
        &self,
        mel: &[f32],
        start: usize,
        valid_from: usize,
        end: usize,
        seed: u64,
        temp: f32,
    ) -> Vec<i16> {
        const FRAME_SIZE: usize = 240;
        const INV_255: f32 = 1.0 / 255.0;
        const TWO_OVER_255: f32 = 2.0 / 255.0;
        const DEEMPH: f32 = 0.86;

        let mut pcm = Vec::with_capacity((end - valid_from) * FRAME_SIZE);
        let mut h = [0.0f32; 448];
        let mut preemph = 0.0f32;
        let mut mel_lin = [0.0f32; 1344];
        let mut inp = [0.0f32; 1344];
        let mut r_proj = [0.0f32; 1344];
        let mut mid = [0.0f32; 224];
        let mut logits = [0.0f32; 256];
        let mut rng = Rng::new(seed);
        // two draws per step, 120 steps per frame
        for _ in 0..start * FRAME_SIZE {
            rng.next_f32();
        }

        // The fine-sample feedback runs continuously across mel frames, exactly as in
        // Apple's own generation (only the unused second audio slot stays zero).
        // Resetting it at a frame start makes the waveform jump at that boundary,
        // which is heard as crackling.
        let mut prev_fine = 0.0f32;
        for f in start..end {
            let mf = &mel[f * 80..(f + 1) * 80];
            Self::matvec_t(&self.w_mel, &self.b_mel, mf, 1344, 80, &mut mel_lin);

            for _step in 0..(FRAME_SIZE / 2) {
                // I = mel_lin + W_audio[0, :] * prev_fine
                for i in 0..1344 {
                    inp[i] = mel_lin[i] + self.w_audio0[i] * prev_fine;
                }
                // R = W_state^T . h + b_state
                Self::matvec_t(&self.w_state, &self.b_state, &h, 1344, 448, &mut r_proj);

                // ---- coarse half: fused GRU, gate order [z, r, n] ----
                let mut hc = [0.0f32; 224];
                for i in 0..224 {
                    let z = 1.0 / (1.0 + (-(inp[i] + r_proj[i])).exp());
                    let r = 1.0 / (1.0 + (-(inp[224 + i] + r_proj[224 + i])).exp());
                    let n = (r * r_proj[448 + i] + inp[448 + i]).tanh();
                    hc[i] = z * h[i] + (1.0 - z) * n;
                }
                self.postnet(&hc, &self.w_c1, &self.b_c1, &self.w_c2, &self.b_c2, &mut mid, &mut logits);
                let coarse_bin = Self::sample_logits(&logits, &mut rng, temp) as f32;
                let coarse_scaled = coarse_bin * TWO_OVER_255 - 1.0;

                // ---- fine half: I2 = I[672..] + coarse_scaled * c_coarse ----
                let mut hf = [0.0f32; 224];
                for i in 0..224 {
                    let iz = inp[672 + i] + coarse_scaled * self.c_coarse[i];
                    let ir = inp[896 + i] + coarse_scaled * self.c_coarse[224 + i];
                    let iny = inp[1120 + i] + coarse_scaled * self.c_coarse[448 + i];
                    let z = 1.0 / (1.0 + (-(iz + r_proj[672 + i])).exp());
                    let r = 1.0 / (1.0 + (-(ir + r_proj[896 + i])).exp());
                    let n = (r * r_proj[1120 + i] + iny).tanh();
                    hf[i] = z * h[224 + i] + (1.0 - z) * n;
                }
                self.postnet(&hf, &self.w_f1, &self.b_f1, &self.w_f2, &self.b_f2, &mut mid, &mut logits);
                let fine_bin = Self::sample_logits(&logits, &mut rng, temp) as f32;
                let fine_scaled = fine_bin * TWO_OVER_255 - 1.0;

                h[0..224].copy_from_slice(&hc);
                h[224..448].copy_from_slice(&hf);
                prev_fine = fine_scaled;

                // Inverse mu-law + 0.86 de-emphasis, emitting [coarse, fine] sample pair
                for x in [coarse_scaled, fine_scaled] {
                    let mag = ((8.0 * x.abs()).exp2() - 1.0) * INV_255;
                    let ulaw = mag.copysign(x);
                    let y = (preemph * DEEMPH + ulaw).clamp(-1.0, 1.0);
                    preemph = y;
                    if f >= valid_from {
                        pcm.push((y * 32767.0) as i16);
                    }
                }
            }
        }
        pcm
    }
}

#[cfg(test)]
mod sampler_tests {
    use super::*;

    #[test]
    fn a_code_without_probability_is_never_taken() {
        // the codes 0..=99 and 200..=255 are impossible; underflow gives them no probability at all
        let mut logits = [-1000.0f32; 256];
        for l in logits.iter_mut().take(200).skip(100) {
            *l = 0.0;
        }
        let mut probs = [0.0f32; 256];
        let sum: f32 = {
            let raw: Vec<f32> = logits.iter().map(|l| l.exp()).collect();
            let total: f32 = raw.iter().sum();
            for i in 0..256 {
                probs[i] = raw[i] / total;
            }
            probs.iter().sum()
        };
        assert_eq!(&probs[..100], &[0.0; 100]);
        for u in [0.0, 1e-30, 0.5, 0.999_999, 0.999_999_9, 1.0 - f32::EPSILON] {
            let c = EspressoWaveRnn::pick(&probs, sum, u);
            assert!((100..200).contains(&c), "u = {}: code {}", u, c);
        }
        // every code with a probability comes up, in proportion
        let mut count = [0usize; 256];
        let mut rng = Rng::new(7);
        for _ in 0..100_000 {
            count[EspressoWaveRnn::sample_logits(&logits, &mut rng, 1.0)] += 1;
        }
        let taken: usize = count.iter().sum();
        for i in 0..256 {
            let expected = probs[i] / sum * taken as f32;
            assert!((count[i] as f32 - expected).abs() <= 4.0 * expected.sqrt().max(1.0), "code {}: {} of {}", i, count[i], expected);
        }
    }
}
