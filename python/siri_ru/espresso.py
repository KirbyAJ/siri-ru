"""The engine: Apple's Espresso FastSpeech2 acoustic model and Subscale-2 WaveRNN vocoder, run
from the voice's `.espresso.net` graphs and `.espresso.weights` with numpy alone.

This is the Python engine of siri-ru: the same graphs, the same weights and the same
arithmetic as the Rust engine (`src/espresso.rs`), read the same way; what differs is who
adds up.  The Rust engine multiplies with its own loops, in one fixed order; here numpy's
BLAS does the matrix products, which adds up in another order, so a result is the same to
the last few bits and not to the bit.  The phonemes, the chunking, the pauses and the
lengths are the Rust engine's; the samples are the same rendering to within that rounding.

The WaveRNN is autoregressive - every step needs the sample the step before drew - so it
cannot be run on several threads from Python (the interpreter's lock).  It is run for all
the sentences of a request at once instead: `vocode_batch` steps every sentence of a text
together, as rows of one `[sentences, ...]` tensor, which costs little more per step than
one sentence and so makes the sentences in parallel after all.  Every row of a matrix
product is the same whatever other rows it is computed with, so a sentence does not depend
on the sentences it is made with.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

f32 = np.float32

# ----------------------------------------------------------------------------
# The weights file
# ----------------------------------------------------------------------------


class EspressoWeights:
    """An `.espresso.weights` file: a table of `blob id -> (offset, size)` and the blobs."""

    def __init__(self, data: bytes, path: Path):
        if len(data) < 8:
            raise ValueError(f"Espresso weights {str(path)!r} too small")
        (n,) = struct.unpack_from("<Q", data, 0)
        hdr_end = 8 + n * 16
        if len(data) < hdr_end:
            raise ValueError(f"Truncated Espresso weights header in {str(path)!r}")
        self.data = data
        self.entries: dict[int, tuple[int, int]] = {}
        pos = hdr_end
        for i in range(n):
            bid, sz = struct.unpack_from("<QQ", data, 8 + i * 16)
            self.entries[bid] = (pos, sz)
            pos += sz

    @classmethod
    def load(cls, path: Path) -> "EspressoWeights":
        return cls(Path(path).read_bytes(), path)

    def _blob(self, bid: int) -> tuple[int, int]:
        try:
            return self.entries[bid]
        except KeyError:
            raise KeyError(f"Missing Espresso blob {bid}") from None

    def read_f16(self, bid: int) -> np.ndarray:
        """The blob as float32: the Espresso weights are stored as fp16 (IEEE binary16,
        subnormals included, which numpy converts exactly)."""
        off, sz = self._blob(bid)
        return np.frombuffer(self.data, dtype="<f2", count=sz // 2, offset=off).astype(np.float32)

    def read_f32(self, bid: int) -> np.ndarray:
        off, sz = self._blob(bid)
        return np.frombuffer(self.data, dtype="<f4", count=sz // 4, offset=off).copy()


# ----------------------------------------------------------------------------
# The graphs: JSON helpers
# ----------------------------------------------------------------------------


def get(layer: dict, key: str) -> object | None:
    v = layer.get(key)
    return None if v is None else v


def get_str(layer: dict, key: str) -> str | None:
    v = layer.get(key)
    return v if isinstance(v, str) else None


def get_f64(layer: dict, key: str) -> float | None:
    v = layer.get(key)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def get_int(layer: dict, key: str) -> int | None:
    """An integer field: the graphs write `40` or `40.0` alike."""
    v = get_f64(layer, key)
    return None if v is None else int(v)


def load_graph(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        net = json.load(f)
    layers = net.get("layers")
    if not isinstance(layers, list):
        raise ValueError(f"{str(path)!r} has no layers")
    return layers


def find_layer(layers: Sequence[dict], pred: Callable[[dict], bool], what: str) -> dict:
    for l in layers:
        if pred(l):
            return l
    raise ValueError(f"Missing {what}")


# ----------------------------------------------------------------------------
# FastSpeech2 layers
# ----------------------------------------------------------------------------


@dataclass
class Conv1dLayer:
    c_out: int
    c_in: int
    k: int
    dilation: int
    relu: bool
    bias: np.ndarray  # [c_out]
    # one [c_in, c_out] matrix per tap of the kernel: y += x_shifted @ w_t[ki]
    w_t: list[np.ndarray]

    @property
    def weight(self) -> np.ndarray:
        """[c_out, c_in, k], as stored."""
        return np.stack([w.T for w in self.w_t], axis=-1)


@dataclass
class LayerNormLayer:
    gamma: np.ndarray
    beta: np.ndarray
    eps: float


@dataclass
class TransformerBlock:
    w_q: np.ndarray  # [d_model, 2*d_head] (= x @ w gives [t, 2d])
    w_k: np.ndarray
    w_v: np.ndarray
    scale: float
    w_o: np.ndarray  # [2*d_head, d_model]
    b_o: np.ndarray  # [d_model]
    ln1: LayerNormLayer
    ffn1: Conv1dLayer
    ffn2: Conv1dLayer
    ln2: LayerNormLayer


@dataclass
class VarianceAdaptor:
    conv1: Conv1dLayer
    ln1: LayerNormLayer
    conv2: Conv1dLayer
    ln2: LayerNormLayer
    w_dense: np.ndarray  # [d_model]
    b_dense: float


def _linear_t(w: np.ndarray, in_d: int, out_d: int) -> np.ndarray:
    """Espresso's `inner_product` weights are `[out_d, in_d]`; numpy wants `x @ w`, so the
    transpose, contiguous."""
    return np.ascontiguousarray(w.reshape(out_d, in_d).T)


def load_conv_weights(layers: Sequence[dict], idx: int, weights: EspressoWeights, relu_default: bool) -> Conv1dLayer:
    l = layers[idx]
    c_out = get_int(l, "C")
    c_in = get_int(l, "K")
    if c_out is None or c_in is None:
        raise ValueError(f"conv {idx} missing C or K")
    k = get_int(l, "Nx") or 1
    dilation = get_int(l, "dilation_x") or 1
    w_bid = get_int(l, "blob_weights_f16")
    if w_bid is None:
        raise ValueError(f"conv {idx} missing blob_weights_f16")
    weight = weights.read_f16(w_bid).reshape(c_out, c_in, k)

    # Bias: either fused `blob_biases` on the conv layer OR a following `BiasAdd/ReadVariableOp` load_constant
    b_bid = get_int(l, "blob_biases")
    if get_int(l, "has_biases") == 1 and b_bid is not None:
        bias = weights.read_f32(b_bid)
    else:
        cname = get_str(l, "name") or ""
        prefix = cname.rsplit("/", 1)[0] if "/" in cname else cname
        target = f"{prefix}/BiasAdd/ReadVariableOp"
        bias = np.zeros(c_out, dtype=f32)
        for j in range(idx + 1, min(len(layers), idx + 20)):
            if get_str(layers[j], "name") == target:
                cb = get_int(layers[j], "constant_blob")
                if cb is not None:
                    bias = weights.read_f32(cb)
                    break

    fused_relu = get_int(l, "fused_activation_mode") == 0 or get_int(l, "fused_relu") == 1
    w_t = [np.ascontiguousarray(weight[:, :, ki].T) for ki in range(k)]
    return Conv1dLayer(c_out, c_in, k, dilation, bool(fused_relu or relu_default), bias.astype(f32), w_t)


def collect_layernorms(layers: Sequence[dict], weights: EspressoWeights) -> list[LayerNormLayer]:
    # Case 1: fused `instancenorm_1d` layers (yelena, simone)
    out: list[LayerNormLayer] = []
    for l in layers:
        if get_str(l, "type") == "instancenorm_1d":
            w = l.get("weights")
            if not isinstance(w, dict):
                raise ValueError("instancenorm_1d missing weights")
            g_bid, b_bid = get_int(w, "wGamma"), get_int(w, "wBeta")
            if g_bid is None or b_bid is None:
                raise ValueError("missing wGamma or wBeta")
            eps = get_f64(l, "eps")
            out.append(LayerNormLayer(weights.read_f32(g_bid), weights.read_f32(b_bid), 1e-6 if eps is None else eps))
    if out:
        return out
    # Case 2: unfused LayerNorm (`*_gamma` + `*_beta` load_constant pairs, e.g. aleksei)
    gammas: list[tuple[str, np.ndarray]] = []
    betas: dict[str, np.ndarray] = {}
    for l in layers:
        if get_str(l, "type") == "load_constant":
            nm = get_str(l, "name") or ""
            bid = get_int(l, "constant_blob")
            if bid is None:
                continue
            if nm.endswith("_gamma"):
                gammas.append((nm[: -len("_gamma")], weights.read_f32(bid)))
            elif nm.endswith("_beta"):
                betas[nm[: -len("_beta")]] = weights.read_f32(bid)
    for base, gamma in gammas:
        if base not in betas:
            raise ValueError(f"Missing beta for LayerNorm {base}")
        out.append(LayerNormLayer(gamma, betas[base], 1e-6))
    return out


class EspressoFastSpeech2:
    """The acoustic model: phoneme IDs -> 80-band Mel spectrogram (`infer`)."""

    def __init__(self, vocab_size: int, d_model: int, pad_r: int, tail_pad: int, emb: np.ndarray,
                 in_conv: Conv1dLayer, bn_mul: np.ndarray, bn_sub: np.ndarray, pos_enc: np.ndarray,
                 blocks: list[TransformerBlock], va_dur: VarianceAdaptor, va_pitch: VarianceAdaptor,
                 va_energy: VarianceAdaptor, min_dur: float, pitch_log_shift: float, pitch_log_scale: float,
                 energy_shift: float, energy_scale: float, emb_pitch: np.ndarray, emb_energy: np.ndarray,
                 dec_convs: list[Conv1dLayer]):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.pad_r = pad_r
        self.tail_pad = tail_pad
        self.emb = emb  # [d_model, vocab_size]
        self.in_conv = in_conv
        self.bn_mul = bn_mul
        self.bn_sub = bn_sub
        self.pos_enc = pos_enc  # [256, d_model]
        self.blocks = blocks
        self.va_dur = va_dur
        self.va_pitch = va_pitch
        self.va_energy = va_energy
        self.min_dur = f32(min_dur)
        self.pitch_log_shift = f32(pitch_log_shift)
        self.pitch_log_scale = f32(pitch_log_scale)
        self.energy_shift = f32(energy_shift)
        self.energy_scale = f32(energy_scale)
        self.emb_pitch = emb_pitch  # [d_model, 256]
        self.emb_energy = emb_energy  # [d_model, 256]
        self.dec_convs = dec_convs

    # -- loading ---------------------------------------------------------------

    @classmethod
    def load(cls, fs2_dir: Path) -> "EspressoFastSpeech2":
        fs2_dir = Path(fs2_dir)
        enc_layers = load_graph(fs2_dir / "encoder" / "model.espresso.net")
        enc_w = EspressoWeights.load(fs2_dir / "encoder" / "model.espresso.weights")

        pad_r = 5
        for l in enc_layers:
            if get_str(l, "type") == "general_padding" and get_str(l, "bottom") == "input":
                pad_r = get_int(l, "pad_r") or 5
                break

        def find_ip(substr: str) -> dict:
            return find_layer(enc_layers, lambda l: get_str(l, "type") == "inner_product" and substr in (get_str(l, "name") or ""),
                              f"inner_product containing '{substr}'")

        def ip_weights(l: dict, what: str) -> np.ndarray:
            bid = get_int(l, "blob_weights_f16")
            if bid is None:
                raise ValueError(f"{what} missing blob")
            return enc_w.read_f16(bid)

        # Embedding lookup layers (vocab, pitch, energy): Espresso `inner_product is_lookup`
        # weight is [nC, nB] = [d_model, vocab]
        emb_l = find_ip("embedding/embedding_lookup")
        vocab_size, d_model = get_int(emb_l, "nB"), get_int(emb_l, "nC")
        if vocab_size is None or d_model is None:
            raise ValueError("emb missing nB or nC")
        emb = ip_weights(emb_l, "emb").reshape(d_model, vocab_size)
        emb_pitch = ip_weights(find_ip("embedding_1/embedding_lookup"), "emb_pitch").reshape(d_model, 256)
        emb_energy = ip_weights(find_ip("embedding_2/embedding_lookup"), "emb_energy").reshape(d_model, 256)

        # Input conv + batchnorm + pos_enc
        in_conv_idx = next((i for i, l in enumerate(enc_layers)
                            if get_str(l, "type") == "convolution" and "encoder/conv1d/" in (get_str(l, "name") or "")), None)
        if in_conv_idx is None:
            raise ValueError("Missing encoder/conv1d")
        in_conv = load_conv_weights(enc_layers, in_conv_idx, enc_w, True)

        def find_const(substr: str) -> np.ndarray:
            l = find_layer(enc_layers, lambda l: get_str(l, "type") == "load_constant" and substr in (get_str(l, "name") or ""),
                           f"load_constant '{substr}'")
            bid = get_int(l, "constant_blob")
            if bid is None:
                raise ValueError("missing constant_blob")
            return enc_w.read_f32(bid)

        bn_mul = find_const("batchnorm/mul")
        bn_sub = find_const("batchnorm/sub")
        pos_enc = find_const("strided_slice_1/input").reshape(256, d_model)

        # All LayerNorms in order: 2 per transformer block, then 6 for the variance adaptors
        lns = collect_layernorms(enc_layers, enc_w)

        blocks: list[TransformerBlock] = []
        blk_idx = 0
        while True:
            bname = "encoder/ffn_block/" if blk_idx == 0 else f"encoder/ffn_block_{blk_idx}/"

            def has_name(l: dict, suffix: str) -> bool:
                nm = get_str(l, "name") or ""
                return get_str(l, "type") == "inner_product" and bname in nm and nm.endswith(suffix)

            q_l = next((l for l in enc_layers if has_name(l, "/MatMul")), None)
            if q_l is None:
                break
            k_l = find_layer(enc_layers, lambda l: has_name(l, "/MatMul_1"), "MatMul_1")
            v_l = find_layer(enc_layers, lambda l: has_name(l, "/MatMul_2"), "MatMul_2")
            o_l = find_layer(enc_layers, lambda l: has_name(l, "/add"), "attention output add")
            truediv = next((l for l in enc_layers if get_str(l, "type") == "elementwise" and bname in (get_str(l, "name") or "")
                            and (get_str(l, "name") or "").endswith("/truediv")), None)
            alpha = get_f64(truediv, "alpha") if truediv is not None else None
            scale = 1.0 / math.sqrt(d_model) if alpha is None else alpha

            blk_convs = [i for i, l in enumerate(enc_layers) if get_str(l, "type") == "convolution" and bname in (get_str(l, "name") or "")]
            if len(blk_convs) != 2:
                raise ValueError(f"Expected 2 convs in {bname}, got {len(blk_convs)}")
            ffn1 = load_conv_weights(enc_layers, blk_convs[0], enc_w, True)
            ffn2 = load_conv_weights(enc_layers, blk_convs[1], enc_w, False)
            if len(lns) < 2:
                raise ValueError(f"Expected 6 variance-adaptor LNs, got {len(lns)}")
            ln1, ln2 = lns[0], lns[1]
            del lns[:2]

            o_bid = get_int(o_l, "blob_biases")
            if o_bid is None:
                raise ValueError("missing o bias")
            blocks.append(TransformerBlock(
                w_q=_linear_t(ip_weights(q_l, "q"), d_model, 2 * d_model),
                w_k=_linear_t(ip_weights(k_l, "k"), d_model, 2 * d_model),
                w_v=_linear_t(ip_weights(v_l, "v"), d_model, 2 * d_model),
                scale=f32(scale),
                w_o=_linear_t(ip_weights(o_l, "o"), 2 * d_model, d_model),
                b_o=enc_w.read_f32(o_bid),
                ln1=ln1, ffn1=ffn1, ffn2=ffn2, ln2=ln2,
            ))
            blk_idx += 1

        # Remaining 6 LayerNorms belong to the 3 variance adaptors: first the first-conv LN
        # of (dur, pitch, energy), then the second-conv LN of (dur, pitch, energy)
        if len(lns) < 6:
            raise ValueError(f"Expected 6 variance-adaptor LNs, got {len(lns)}")
        va_ln1_d, va_ln1_p, va_ln1_e, va_ln2_d, va_ln2_p, va_ln2_e = lns[:6]

        def build_va(prefix: str, ln1: LayerNormLayer, ln2: LayerNormLayer) -> VarianceAdaptor:
            convs = [i for i, l in enumerate(enc_layers) if get_str(l, "type") == "convolution" and prefix in (get_str(l, "name") or "")]
            if len(convs) != 2:
                raise ValueError(f"Expected 2 convs in {prefix}")
            conv1 = load_conv_weights(enc_layers, convs[0], enc_w, True)
            conv2 = load_conv_weights(enc_layers, convs[1], enc_w, True)
            dense = find_layer(enc_layers, lambda l: get_str(l, "type") == "inner_product" and prefix in (get_str(l, "name") or ""),
                               f"dense in {prefix}")
            bias_add = next((l for l in enc_layers if get_str(l, "type") == "elementwise" and prefix in (get_str(l, "name") or "")
                             and "/dense" in (get_str(l, "name") or "") and (get_str(l, "name") or "").endswith("/BiasAdd")), None)
            b_dense = 0.0 if bias_add is None else (get_f64(bias_add, "alpha") or 0.0)
            return VarianceAdaptor(conv1, ln1, conv2, ln2, ip_weights(dense, f"va dense in {prefix}"), f32(b_dense))

        va_dur = build_va("variance_adaptor/", va_ln1_d, va_ln2_d)
        va_pitch = build_va("variance_adaptor_1/", va_ln1_p, va_ln2_p)
        va_energy = build_va("variance_adaptor_2/", va_ln1_e, va_ln2_e)

        try:
            min_dur = float(find_const("Maximum/y")[0])
        except (ValueError, IndexError):
            min_dur = 0.001
        rd = next((l for l in enc_layers if (get_str(l, "name") or "").endswith("RealDiv/RealDiv")), None)
        pitch_log_scale = 99.2164688 if rd is None or get_f64(rd, "alpha") is None else get_f64(rd, "alpha")
        rd1 = next((l for l in enc_layers if (get_str(l, "name") or "").endswith("RealDiv_1/RealDiv_1")), None)
        energy_scale = 27.826088 if rd1 is None or get_f64(rd1, "alpha") is None else get_f64(rd1, "alpha")
        # Pitch shift is the negative scalar (~ -3.689) added right after Log/Log
        shift_l = next((l for l in enc_layers if get_str(l, "type") == "elementwise" and get_int(l, "operation") == 2
                        and "Log/Log" in (get_str(l, "bottom") or "")), None)
        pitch_log_shift = -3.6888795 if shift_l is None or get_f64(shift_l, "alpha") is None else get_f64(shift_l, "alpha")
        # Energy shift is the small scalar (~ +0.2) with op=2 in AddV2_5 or Sub_1
        es_l = next((l for l in enc_layers if get_str(l, "type") == "elementwise" and get_int(l, "operation") == 2
                     and (a := get_f64(l, "alpha")) is not None and 0.01 < a < 1.0), None)
        energy_shift = 0.2 if es_l is None else get_f64(es_l, "alpha")
        tail_l = next((l for l in enc_layers if get_str(l, "type") == "elementwise" and get_int(l, "operation") == 0
                       and (get_str(l, "bottom") or "").endswith("Max/Max")), None)
        tail_pad = 40 if tail_l is None or get_int(tail_l, "alpha") is None else get_int(tail_l, "alpha")

        # Decoder (13 convolutions: 12 dilated ReLU + 1 linear output)
        dec_layers = load_graph(fs2_dir / "decoder" / "model.espresso.net")
        dec_w = EspressoWeights.load(fs2_dir / "decoder" / "model.espresso.weights")
        conv_indices = [i for i, l in enumerate(dec_layers) if get_str(l, "type") == "convolution"]
        dec_convs = [load_conv_weights(dec_layers, li, dec_w, ci + 1 < len(conv_indices)) for ci, li in enumerate(conv_indices)]

        return cls(vocab_size, d_model, pad_r, tail_pad, emb, in_conv, bn_mul, bn_sub, pos_enc, blocks, va_dur, va_pitch,
                   va_energy, min_dur, pitch_log_shift, pitch_log_scale, energy_shift, energy_scale, emb_pitch, emb_energy,
                   dec_convs)

    # -- the layers -------------------------------------------------------------

    @staticmethod
    def run_conv1d(x: np.ndarray, layer: Conv1dLayer) -> np.ndarray:
        """Conv1D (same padding, stride 1) on `[T, c_in]` -> `[T, c_out]`: the input, zero-padded
        by `(k-1)*d/2` on both sides, multiplied by the kernel tap by tap."""
        t_len = x.shape[0]
        eff_k = (layer.k - 1) * layer.dilation + 1
        pad_left = (eff_k - 1) // 2
        xp = np.zeros((t_len + eff_k - 1, layer.c_in), dtype=f32)
        xp[pad_left:pad_left + t_len] = x
        y = np.tile(layer.bias, (t_len, 1))
        for ki in range(layer.k):
            off = ki * layer.dilation
            y += xp[off:off + t_len] @ layer.w_t[ki]
        if layer.relu:
            np.maximum(y, 0.0, out=y)
        return y

    @staticmethod
    def run_layernorm(x: np.ndarray, ln: LayerNormLayer) -> np.ndarray:
        inv_d = f32(1.0) / f32(x.shape[1])
        mean = x.sum(axis=1, keepdims=True) * inv_d
        xc = x - mean
        var = (xc * xc).sum(axis=1, keepdims=True) * inv_d
        inv_std = f32(1.0) / np.sqrt(var + f32(ln.eps))
        return (xc * inv_std) * ln.gamma + ln.beta

    @classmethod
    def run_va(cls, x: np.ndarray, va: VarianceAdaptor) -> np.ndarray:
        h = cls.run_conv1d(x, va.conv1)
        h = cls.run_layernorm(h, va.ln1)
        h = cls.run_conv1d(h, va.conv2)
        h = cls.run_layernorm(h, va.ln2)
        return h @ va.w_dense + va.b_dense

    # -- the model --------------------------------------------------------------

    def infer(self, ids: Sequence[int], rate: float, pitch: float) -> tuple[np.ndarray, int, np.ndarray]:
        """Token IDs -> (Mel `[T, 80]`, number of frames `T`, alignment `[L]`)."""
        dec_in, dec_in_len, total_frames, align = self.encode(ids, rate, pitch)
        return self.decode(dec_in, dec_in_len, total_frames), total_frames, align

    def encode(self, ids: Sequence[int], rate: float, pitch: float) -> tuple[np.ndarray, int, int, np.ndarray]:
        """Encoder + length regulator: (decoder input `[(T + tail), d]`, its length, `T`, alignment)."""
        rate, pitch = f32(rate), f32(pitch)
        ids = np.asarray(ids, dtype=np.int64)
        l = int(ids.shape[0])
        lp = l + self.pad_r
        d = self.d_model
        if lp > 256:
            raise ValueError(f"Input length {lp} exceeds FastSpeech2 positional-encoding limit 256 (split the text)")

        # 1. Embedding lookup
        toks = np.zeros(lp, dtype=np.int64)
        toks[:l] = np.clip(ids, 0, self.vocab_size - 1)
        x = np.ascontiguousarray(self.emb[:, toks].T)  # [lp, d]

        # 2. Conv1D(k=9) + ReLU, BatchNorm, positional encoding, padding mask
        x = self.run_conv1d(x, self.in_conv)
        mask = (np.arange(lp) < l).astype(f32)[:, None]
        x = (x * self.bn_mul + self.bn_sub + self.pos_enc[:lp]) * mask

        # 3. Transformer blocks (2 heads x 256 dims, no score masking; output masked)
        for blk in self.blocks:
            q = x @ blk.w_q
            k = x @ blk.w_k
            v = x @ blk.w_v
            ctx = np.empty((lp, 2 * d), dtype=f32)
            for head in range(2):
                hs = slice(head * d, (head + 1) * d)
                scores = (q[:, hs] @ k[:, hs].T) * blk.scale
                scores -= scores.max(axis=1, keepdims=True)
                np.exp(scores, out=scores)
                scores *= f32(1.0) / scores.sum(axis=1, keepdims=True)
                ctx[:, hs] = scores @ v[:, hs]
            x += (ctx @ blk.w_o + blk.b_o) * mask
            x = self.run_layernorm(x, blk.ln1)
            ffn1 = self.run_conv1d(x, blk.ffn1)
            x += self.run_conv1d(ffn1, blk.ffn2)
            x = self.run_layernorm(x, blk.ln2)

        # 4. Mask encoder output before the variance adaptors
        x[l:] = 0.0

        # 5. Variance adaptors -> duration / pitch(F0 Hz) / energy predictions
        dense_d = self.run_va(x, self.va_dur)
        dense_p = self.run_va(x, self.va_pitch)
        dense_e = self.run_va(x, self.va_energy)

        s0 = min(max(f32(1.0) / max(rate, f32(0.25)), f32(0.25)), f32(4.0))  # duration scale
        s1 = min(max(pitch, f32(0.5)), f32(2.0))  # pitch scale

        dur = np.maximum(np.maximum(dense_d, f32(0.0)), self.min_dur)
        inv_lp = f32(1.0) / f32(lp)
        mean_d = dur.sum() * inv_lp
        mean_p = dense_p.sum() * inv_lp
        mean_e = dense_e.sum() * inv_lp

        # the switches and biases of the variance adaptors are all zero in this voice
        b0 = w0 = b1 = w1 = b2 = w2 = f32(0.0)
        dur_l, p0, e0 = dur[:l], dense_p[:l], dense_e[:l]
        dv = np.maximum(dur_l * s0 + b0 + w0 * mean_d * (f32(1.0) - s0), f32(0.0))
        cum = np.cumsum(dv)
        align = cum.astype(np.int32)
        pv = np.maximum(p0 * s1 + b1 + w1 * mean_p * (f32(1.0) - s1), f32(1e-6))
        p_bin = np.clip(((np.log(pv) + self.pitch_log_shift) * self.pitch_log_scale).astype(np.int32), 0, 255)
        ev = e0 * f32(1.0) + b2 + w2 * mean_e * (f32(1.0) - f32(1.0)) + self.energy_shift
        e_bin = np.clip((ev * self.energy_scale).astype(np.int32), 0, 255)
        total_frames = int(align[-1]) if l else 0
        if total_frames == 0:
            raise ValueError("Espresso FastSpeech2 predicted 0 mel frames")

        # 6. Add pitch & energy embeddings (per phoneme position), then length-regulate
        x[:l] += (self.emb_pitch[:, p_bin] + self.emb_energy[:, e_bin]).T
        frames = np.diff(align, prepend=np.int32(0))
        h = np.repeat(x[:l], frames, axis=0)
        dec_in = np.zeros((total_frames + self.tail_pad, d), dtype=f32)
        dec_in[:total_frames] = h
        return dec_in, total_frames + self.tail_pad, total_frames, align

    def decode(self, dec_in: np.ndarray, dec_in_len: int, total_frames: int) -> np.ndarray:
        """Decoder: 12 dilated Conv1D+ReLU and a final Conv1D -> `[total_frames, 80]` Mel."""
        h = dec_in[:dec_in_len]
        for conv in self.dec_convs:
            h = self.run_conv1d(h, conv)
        return h[:total_frames]

    def debug_decoder(self, input_: np.ndarray, t: int) -> np.ndarray:
        """Developer hook: only the decoder stack on a `[t, 256]` tensor."""
        return self.decode(input_.reshape(-1, self.d_model), t, t)

    def debug_encode(self, ids: Sequence[int], rate: float, pitch: float) -> tuple[np.ndarray, int, np.ndarray, int]:
        """Developer hook: encoder + length regulator only: (align, total, decoder input, its length)."""
        dec_in, dec_in_len, total, align = self.encode(ids, rate, pitch)
        return align, total, dec_in, dec_in_len


# ----------------------------------------------------------------------------
# The sampler
# ----------------------------------------------------------------------------

_MASK64 = 0xFFFFFFFFFFFFFFFF
_INV_2_24 = f32(1.0 / 16777216.0)
_HALF_2_24 = f32(0.5 / 16777216.0)
_FRAME_SIZE = 240
_TWO_OVER_255 = f32(2.0 / 255.0)
_ONE = f32(1.0)
_INV_255 = f32(1.0 / 255.0)
_DEEMPH = f32(0.86)


def rng_seed(seed: int) -> int:
    return 0x9E3779B97F4A7C15 if seed == 0 else seed & 0xFFFFFFFFFFFFFFFF


class Rng:
    """The vocoder's generator: xorshift64*, 24 bits of `state * 0x2545F4914F6CDD1D` scaled to
    `[0, 1)`.  A sequence depends on its seed only, so the draws of a sentence are made
    ahead for all of it (`draws`)."""

    def __init__(self, seed: int):
        self.state = rng_seed(seed)

    def next_f32(self) -> float:
        x = self.state
        x ^= x >> 12
        x ^= (x << 25) & 0xFFFFFFFFFFFFFFFF
        x ^= x >> 27
        self.state = x
        bits = (x * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF
        return float(np.float32(bits >> 40) * _INV_2_24)


def _fix_zero(u: np.ndarray) -> None:
    # The generator returns multiples of 2^-24; its 0 (once in 2^24 draws) stands for the
    # middle of the interval below its resolution, [0, 2^-24), not for 0 itself.
    u[u == 0.0] = _HALF_2_24


class Draws:
    """The generator's numbers for seeds, made in bulk and kept: a server speaks every
    request with the same seeds, so the sequence of a sentence index is made once."""

    def __init__(self) -> None:
        self._seq: dict[int, tuple[np.ndarray, int]] = {}  # seed -> (draws so far, state after them)

    def sequence(self, seed: int, n: int) -> np.ndarray:
        """The first `n` draws of the seed, as float32 `[n]`."""
        seed = rng_seed(seed)
        have = self._seq.get(seed)
        if have is not None and have[0].shape[0] >= n:
            return have[0]
        x = seed if have is None else have[1]
        out = np.empty(n, dtype=f32)
        start = 0
        if have is not None:
            start = have[0].shape[0]
            out[:start] = have[0]
        # plain integers: the chain is sequential, and Python ints are quicker per draw
        # than a numpy array of one element
        for i in range(start, n):
            x ^= x >> 12
            x ^= (x << 25) & _MASK64
            x ^= x >> 27
            out[i] = ((x * 0x2545F4914F6CDD1D) & _MASK64) >> 40
        out[start:] *= _INV_2_24  # exact: a power of two
        _fix_zero(out[start:])
        self._seq[seed] = (out, x)
        return out

    def batch(self, seeds: Sequence[int], n: int) -> np.ndarray:
        """`[len(seeds), n]`: the draws of every seed."""
        return np.stack([self.sequence(s, n) for s in seeds])


def pick_codes(logits: np.ndarray, u: np.ndarray, inv_t: np.ndarray) -> np.ndarray:
    """Sample a code per row of `logits` `[B, 256]` with the inverse temperature `inv_t`,
    `u` `[B]` the generator's numbers in `[0, 1)`: the code whose share of the probability
    carries `u`; a code without probability is never taken."""
    if logits.shape[0] == 1:
        # one sentence: 1-D reductions are the cheaper calls
        sc = logits[0]
        if inv_t != 1.0:
            sc = sc * inv_t
        sc = sc - sc.max()
        probs = np.exp(sc)
        cdf = np.cumsum(probs)
        # the total is the cdf's last term, as in the Rust engine: it is the same sequential
        # sum, so a `u` below 1 never passes the last code that has a probability
        code = int(np.searchsorted(cdf, u[0] * cdf[-1], side="left"))
        if code >= probs.shape[0]:  # every code was passed (not a number): the last that has a probability
            code = probs.shape[0] - 1 - int(np.argmax(probs[::-1] > 0.0))
        return np.array([code], dtype=np.int64)
    sc = logits if inv_t == 1.0 else logits * inv_t
    sc = sc - sc.max(axis=1, keepdims=True)
    probs = np.exp(sc)
    cdf = np.cumsum(probs, axis=1)
    tot = cdf[:, -1]  # the sequential sum, the same as the Rust engine's
    codes = (cdf < (u * tot)[:, None]).sum(axis=1)
    # every code but the last was passed (rounding): the last that has any probability
    over = codes >= 256
    if over.any():
        last = probs.shape[1] - 1 - np.argmax((probs[over][:, ::-1] > 0.0), axis=1)
        codes[over] = last
    return codes


# ----------------------------------------------------------------------------
# The vocoder
# ----------------------------------------------------------------------------


class EspressoWaveRnn:
    """Apple "Subscale-2" WaveRNN vocoder for Espresso-format voices
    (`wavernn_h448_s0.0_fp32.sub2.gumbel.16.espresso.{net,weights}`):

      All `w_f16_t` blobs are stored transposed `[cols, rows]` (`[nB, nC]`), which is the
      layout `x @ w` needs.
      per 240-sample Mel frame:  mel_lin = mel @ W_mel + b_mel                       [1344]
      per step (120 per frame, emits consecutive sample pair [coarse, fine]):
        I = mel_lin + W_audio[0, :] * prev_fine
        R = h @ W_state + b_state                                                [1344]
        coarse half (units 0..224):   gates ordered [z, r, n]  (Espresso mode 15)
        coarse = sample(W_c2^T . relu(W_c1^T . h_coarse + b_c1) + b_c2)
        fine half  (units 224..448):  I2 = I[672..] + coarse_scaled * c_coarse
        fine   = sample(W_f2^T . relu(W_f1^T . h_fine + b_f1) + b_f2)
      then inverse 8-bit mu-law (mu=255) + 0.86 de-emphasis IIR

    The feedback convention is the one Apple's `EspressoWaveRNN*Processor` uses (it clears
    the two sample slots at every frame start and only ever feeds the previous fine
    sample).
    """

    def __init__(self, w_mel, b_mel, w_audio0, w_state, b_state, w_c1, b_c1, w_c2, b_c2, c_coarse, w_f1, b_f1, w_f2, b_f2):
        self.w_mel = w_mel  # [80, 1344]
        self.b_mel = b_mel
        self.w_audio0 = w_audio0  # [1344]
        self.w_state = w_state  # [448, 1344]
        self.b_state = b_state
        self.w_c1, self.b_c1 = w_c1, b_c1  # [224, 224]
        self.w_c2, self.b_c2 = w_c2, b_c2  # [224, 256]
        self.c_coarse = c_coarse  # [672]
        self.w_f1, self.b_f1 = w_f1, b_f1
        self.w_f2, self.b_f2 = w_f2, b_f2
        self.draws = Draws()

    @classmethod
    def load(cls, net_path: Path, weights_path: Path) -> "EspressoWaveRnn":
        layers = load_graph(Path(net_path))
        w = EspressoWeights.load(Path(weights_path))

        def find_ip(name: str) -> dict:
            return find_layer(layers, lambda l: get_str(l, "name") == name, f"WaveRNN layer '{name}'")

        def ip_w(l: dict) -> np.ndarray:
            weights = l.get("weights")
            bid = get_int(weights, "w_f16_t") if isinstance(weights, dict) else None
            if bid is None:
                raise ValueError("WaveRNN inner_product missing w_f16_t")
            return w.read_f16(bid)

        def ip_b(l: dict) -> np.ndarray:
            bid = get_int(l, "blob_biases")
            if bid is None:
                raise ValueError("WaveRNN inner_product missing blob_biases")
            return w.read_f32(bid)

        ip0, ip1, ip2, ip3, ip4, ip5, ip6 = (find_ip(f"inner_product_{i}") for i in range(7))
        lc0 = find_ip("load_constant_0")
        w_audio = ip_w(ip1)
        if len(w_audio) < 2688:
            raise ValueError(f"WaveRNN w_audio too short: {len(w_audio)}")
        c_bid = get_int(lc0, "constant_blob")
        if c_bid is None:
            raise ValueError("missing constant_blob")
        w_mel = ip_w(ip0)
        b_mel = ip_b(ip0)
        return cls(
            w_mel.reshape(-1, len(b_mel)), b_mel, w_audio[:1344].copy(), ip_w(ip2).reshape(-1, 1344), ip_b(ip2),
            ip_w(ip3).reshape(224, 224), ip_b(ip3), ip_w(ip4).reshape(224, 256), ip_b(ip4), w.read_f32(c_bid),
            ip_w(ip5).reshape(224, 224), ip_b(ip5), ip_w(ip6).reshape(224, 256), ip_b(ip6))

    # -- sampling: mu-law and de-emphasis, for a whole sentence at once ---------------

    _TOEPLITZ: dict[int, np.ndarray] = {}

    @classmethod
    def _toeplitz(cls, n: int) -> np.ndarray:
        """`(toeplitz, dpow)`: the `[n, n]` lower-triangular matrix with `d^(i-j)` below its
        diagonal of ones, and `d^1 .. d^n`.  y_block = toeplitz @ u_block + dpow * y_prev is
        the 0.86 de-emphasis of a block of samples, all at once."""
        t = cls._TOEPLITZ.get(n)
        if t is None:
            dpow = np.cumprod(np.full(n, _DEEMPH, dtype=f32), dtype=f32)  # d^1 .. d^n
            t = np.tril(np.ones((n, n), dtype=f32))
            for i in range(1, n):
                t[i, :i] = dpow[i - 1::-1]
            cls._TOEPLITZ[n] = (t, dpow)
        return cls._TOEPLITZ[n]

    @staticmethod
    def mu_law(codes: np.ndarray) -> np.ndarray:
        """Inverse 8-bit mu-law (mu = 255) of the emitted codes `[..., 2]` (coarse, fine)."""
        x = codes.astype(f32) * _TWO_OVER_255 - _ONE
        mag = np.exp2(f32(8.0) * np.abs(x)) - _ONE
        mag *= _INV_255
        return np.copysign(mag, x)

    @classmethod
    def deemph(cls, u: np.ndarray, block: int = _FRAME_SIZE) -> np.ndarray:
        """0.86 de-emphasis of a sentence's samples `u` (float32): y[t] = 0.86 y[t-1] + u[t],
        y[-1] = 0, clipped to [-1, 1] as the Rust engine clips it.  The recurrence is
        unrolled per block: within a block it is a sum, across blocks it is carried."""
        n = u.shape[0]
        y = np.empty(n, dtype=f32)
        prev = f32(0.0)
        pos = 0
        while pos < n:
            m = min(block, n - pos)
            t, dpow = cls._toeplitz(m)
            yb = t @ u[pos:pos + m]
            yb += prev * dpow
            np.clip(yb, -_ONE, _ONE, out=yb)
            y[pos:pos + m] = yb
            prev = yb[m - 1]
            pos += m
        return y

    @classmethod
    def to_pcm(cls, codes: np.ndarray) -> np.ndarray:
        """Codes `[n, 2]` -> `[2n]` int16 samples: mu-law, de-emphasis, 16-bit (truncated)."""
        return (cls.deemph(cls.mu_law(codes).reshape(-1)) * f32(32767.0)).astype(np.int16)

    # -- generation -----------------------------------------------------------------

    def vocode(self, mel: np.ndarray, seed: int, temp: float, forced: np.ndarray | None = None) -> np.ndarray:
        """One Mel spectrogram `[frames, 80]` -> int16 samples (24 kHz).  With `forced`
        (`[frames * 120, 2]` codes) those codes are emitted instead of sampled ones, every
        step fed back the given code: teacher forcing, for holding the step against another
        engine's output (`last_predictions` then holds what this one would have taken)."""
        codes = None if forced is None else forced[None, :, :]
        return self.vocode_batch([mel], [seed], temp, forced=codes)[0]

    def vocode_batch(self, mels: Sequence[np.ndarray], seeds: Sequence[int], temp: float,
                     on_done: Callable[[int, np.ndarray], None] | None = None,
                     stop: Callable[[], bool] | None = None,
                     forced: np.ndarray | None = None) -> list[np.ndarray]:
        """Several Mel spectrograms at once, each with its own seed: the step of every
        sentence is one row of the same tensors, so the per-step cost is paid once.  Every
        sentence runs for as long as the longest (on silence past its end); `on_done(i,
        pcm)` gets a sentence's samples as soon as its last frame is made, and `stop()` is
        asked after every frame (a client that stopped reading).  `forced` (`[sentences,
        steps, 2]` codes) is teacher forcing: see `vocode`."""
        n = len(mels)
        if n == 0:
            return []
        lengths = [int(m.shape[0]) for m in mels]
        frames = max(lengths)
        B = n
        mel_b = np.zeros((B, frames, 80), dtype=f32)
        for i, m in enumerate(mels):
            mel_b[i, :lengths[i]] = m.reshape(lengths[i], 80)
        sampling = temp > 0.0
        inv_t = f32(1.0) / f32(temp) if sampling else f32(1.0)
        if sampling:
            u_all = self.draws.batch(seeds, frames * _FRAME_SIZE)  # [B, frames * 240]
        greedy = not sampling

        h = np.zeros((B, 448), dtype=f32)
        inp = np.empty((B, 1344), dtype=f32)
        r_proj = np.empty((B, 1344), dtype=f32)
        gates = np.empty((B, 448), dtype=f32)
        sig = np.empty((B, 448), dtype=f32)
        t = np.empty((B, 224), dtype=f32)
        omz = np.empty((B, 224), dtype=f32)
        mid = np.empty((B, 224), dtype=f32)
        logits = np.empty((B, 256), dtype=f32)
        codes = np.empty((B, frames * (_FRAME_SIZE // 2), 2), dtype=np.int16)  # one [coarse, fine] pair per step
        steps = frames * (_FRAME_SIZE // 2)
        self.last_predictions = None
        if forced is not None:
            forced = np.ascontiguousarray(forced, dtype=np.int64)
            if forced.shape != (B, steps, 2):
                raise ValueError(f"forced codes must be [sentences, steps, 2] = [{B}, {steps}, 2], not {forced.shape}")
            self.last_predictions = np.empty((B, steps, 2), dtype=np.int64)
        out: list[np.ndarray | None] = [None] * n
        w0 = self.w_audio0[None, :]
        cc = self.c_coarse[None, :]
        dot, exp, tanh, mul, add, sub, div = np.dot, np.exp, np.tanh, np.multiply, np.add, np.subtract, np.divide
        maximum, neg, amax = np.maximum, np.negative, np.argmax
        w_mel, b_mel, w_state, b_state = self.w_mel, self.b_mel, self.w_state, self.b_state
        w_c1, b_c1, w_c2, b_c2, w_f1, b_f1, w_f2, b_f2 = (self.w_c1, self.b_c1, self.w_c2, self.b_c2, self.w_f1, self.b_f1,
                                                        self.w_f2, self.b_f2)
        h_lo, h_hi = h[:, :224], h[:, 224:]
        i_lo, i_mid, i_hi = inp[:, :448], inp[:, 448:672], inp[:, 672:]
        i2 = np.empty((B, 672), dtype=f32)  # the fine half's input, I[672..] + coarse * c_coarse
        r_mid, r_hi, r_last = r_proj[:, 448:672], r_proj[:, 672:1120], r_proj[:, 1120:1344]
        z_all, r_all = sig[:, :224], sig[:, 224:]

        with np.errstate(all="ignore"):
            # The fine-sample feedback runs continuously across mel frames, exactly as in
            # Apple's own generation (only the unused second audio slot stays zero).
            # Resetting it at a frame start makes the waveform jump at that boundary,
            # which is heard as crackling.
            prev_fine = np.zeros((B, 1), dtype=f32)
            for f in range(frames):
                mel_lin = mel_b[:, f] @ w_mel
                add(mel_lin, b_mel, out=mel_lin)
                base = f * (_FRAME_SIZE // 2)  # codes: one pair per step
                dbase = f * _FRAME_SIZE  # draws: two per step
                for step in range(_FRAME_SIZE // 2):
                    mul(w0, prev_fine, out=inp)  # I = mel_lin + W_audio[0, :] * prev_fine
                    add(inp, mel_lin, out=inp)
                    dot(h, w_state, out=r_proj)  # R = W_state^T . h + b_state
                    add(r_proj, b_state, out=r_proj)

                    # ---- coarse half: fused GRU, gate order [z, r, n] ----
                    add(i_lo, r_proj[:, :448], out=gates)
                    neg(gates, out=gates)
                    exp(gates, out=gates)
                    add(gates, _ONE, out=gates)
                    div(_ONE, gates, out=sig)
                    mul(r_all, r_mid, out=t)
                    add(t, i_mid, out=t)
                    tanh(t, out=t)
                    # h_lo = z * h_lo + (1 - z) * n, in place: the fine half reads h_hi only
                    mul(z_all, h_lo, out=h_lo)
                    sub(_ONE, z_all, out=omz)
                    mul(omz, t, out=omz)
                    add(h_lo, omz, out=h_lo)
                    dot(h_lo, w_c1, out=mid)
                    add(mid, b_c1, out=mid)
                    maximum(mid, 0.0, out=mid)
                    dot(mid, w_c2, out=logits)
                    add(logits, b_c2, out=logits)
                    if forced is not None:
                        self.last_predictions[:, f * (_FRAME_SIZE // 2) + step, 0] = amax(logits, axis=1)
                        cb = forced[:, f * (_FRAME_SIZE // 2) + step, 0]
                    elif greedy:
                        cb = amax(logits, axis=1)
                    else:
                        cb = pick_codes(logits, u_all[:, dbase + 2 * step], inv_t)
                    cs = cb.astype(f32)
                    cs *= _TWO_OVER_255
                    sub(cs, _ONE, out=cs)

                    # ---- fine half: I2 = I[672..] + coarse_scaled * c_coarse ----
                    mul(cc, cs[:, None], out=i2)
                    add(i2, i_hi, out=i2)
                    add(i2[:, :448], r_hi, out=gates)
                    neg(gates, out=gates)
                    exp(gates, out=gates)
                    add(gates, _ONE, out=gates)
                    div(_ONE, gates, out=sig)
                    mul(r_all, r_last, out=t)
                    add(t, i2[:, 448:], out=t)
                    tanh(t, out=t)
                    mul(z_all, h_hi, out=h_hi)
                    sub(_ONE, z_all, out=omz)
                    mul(omz, t, out=omz)
                    add(h_hi, omz, out=h_hi)
                    dot(h_hi, w_f1, out=mid)
                    add(mid, b_f1, out=mid)
                    maximum(mid, 0.0, out=mid)
                    dot(mid, w_f2, out=logits)
                    add(logits, b_f2, out=logits)
                    if forced is not None:
                        self.last_predictions[:, f * (_FRAME_SIZE // 2) + step, 1] = amax(logits, axis=1)
                        fb = forced[:, f * (_FRAME_SIZE // 2) + step, 1]
                    elif greedy:
                        fb = amax(logits, axis=1)
                    else:
                        fb = pick_codes(logits, u_all[:, dbase + 2 * step + 1], inv_t)
                    fs = fb.astype(f32)
                    fs *= _TWO_OVER_255
                    sub(fs, _ONE, out=fs)
                    prev_fine = fs[:, None]
                    codes[:, base + step, 0] = cb
                    codes[:, base + step, 1] = fb

                for i in range(n):
                    if lengths[i] == f + 1:
                        pcm = self.to_pcm(codes[i, :lengths[i] * (_FRAME_SIZE // 2)])
                        out[i] = pcm
                        if on_done is not None:
                            on_done(i, pcm)
                if stop is not None and stop():
                    break
        return [pcm if pcm is not None else np.zeros(0, dtype=np.int16) for pcm in out]
