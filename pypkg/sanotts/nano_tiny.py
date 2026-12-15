"""
The "tiny" voice runtime: Piper phoneme ids -> per-frame synth controls -> harmonic-plus-noise audio.

A tiny voice is one small convolutional network (26,435 weights for en-hfc-26k) that predicts phoneme durations
and, for every 256-sample frame, the 66 controls of the fixed harmonic-plus-noise synth in nano_dsp: log pitch,
a voicing logit, a 40-band harmonic and a 24-band noise log envelope. There is no mel spectrogram and no neural
decoder; the synth is the one the nano voices use, and its only stored numbers are 80 harmonic phase constants.

Package: meta.json (runtime "tiny") + one blob, tiny_f16.bin, whose layout is documented in parse_blob(). The same
blob is read by the C99 runtime (mcu/src/snt_tiny.c) and the browser runtime (web/tiny_voice.js).
"""
from __future__ import annotations

from dataclasses import dataclass
import struct

import numpy as np

from . import nano_dsp

MAGIC = b"SNT1"
HEADER_BYTES = 64
N_THETA = 80
N_OUT = 66
FLAG_MINPHASE, FLAG_MP_NOCLAMP = 1, 2


class TinyFormatError(ValueError):
    pass


@dataclass
class _Block:
    dw_w: np.ndarray   # [d, kern]
    dw_b: np.ndarray
    n_w: np.ndarray
    n_b: np.ndarray
    p1_w: np.ndarray   # [d*mult, d]
    p1_b: np.ndarray
    p2_w: np.ndarray   # [d, d*mult]
    p2_b: np.ndarray
    gamma: np.ndarray


@dataclass
class SynthParams:
    """The fields nano_dsp._Synth reads from a DspWeights; a tiny voice has no control network of its own."""
    theta: np.ndarray
    minphase: bool
    mp_noclamp: bool
    harm_bands: int
    noise_bands: int
    noise_fft: int


@dataclass
class TinyWeights:
    vocab: int
    e: int
    d: int
    kern: int
    mult: int
    emb: np.ndarray       # [vocab, e]
    proj_w: np.ndarray    # [d, e]
    proj_b: np.ndarray
    tok: list
    dur_w: np.ndarray     # [d]
    dur_b: float
    pos_w: np.ndarray     # [d, 3]
    pos_b: np.ndarray
    frm: list
    head_w: np.ndarray    # [66, d]
    head_b: np.ndarray
    synth: SynthParams

    @property
    def n_weights(self) -> int:
        n = self.emb.size + self.proj_w.size + self.proj_b.size + self.dur_w.size + 1 + self.pos_w.size
        n += self.pos_b.size + self.head_w.size + self.head_b.size
        for b in self.tok + self.frm:
            n += sum(getattr(b, f).size for f in _Block.__dataclass_fields__)
        return n


def parse_blob(data: bytes) -> TinyWeights:
    """tiny_f16.bin, little-endian:

    0   char[4] "SNT1"; u16 version (1); u16 header_bytes (64)
    8   u16 vocab, e, d, n_tok, n_frm, kern, mult, n_out (66)
    24  u16 harm_bands, noise_bands, noise_fft, flags (bit 0 minimum phase, bit 1 min phase from the unclamped envelope)
    32  u32 n_weights; f32 reserved; 24 zero bytes
    64  f32[80] theta (harmonic phase constants)
    384 f16[n_weights]: emb [vocab, e]; proj.w [d, e]; proj.b [d]; n_tok token blocks; dur.w [d]; dur.b [1];
        pos.w [d, 3]; pos.b [d]; n_frm frame blocks; head.w [66, d]; head.b [66].
        A block: dw.w [d, kern]; dw.b [d]; norm.w [d]; norm.b [d]; p1.w [d*mult, d]; p1.b [d*mult];
        p2.w [d, d*mult]; p2.b [d]; gamma [d].
    """
    if len(data) < HEADER_BYTES + 4 * N_THETA or data[:4] != MAGIC:
        raise TinyFormatError("not a tiny voice blob (bad magic or too short)")
    version, hdr = struct.unpack_from("<HH", data, 4)
    if version != 1 or hdr != HEADER_BYTES:
        raise TinyFormatError(f"unsupported tiny blob version {version} / header {hdr}")
    vocab, e, d, n_tok, n_frm, kern, mult, n_out = struct.unpack_from("<8H", data, 8)
    hb, nb, nfft, flags = struct.unpack_from("<4H", data, 24)
    (n_w,) = struct.unpack_from("<I", data, 32)
    if n_out != N_OUT or hb + nb + 2 != N_OUT:
        raise TinyFormatError(f"unexpected output size {n_out} ({hb} harmonic + {nb} noise bands)")
    if kern % 2 != 1 or min(vocab, e, d, kern, mult) < 1:
        raise TinyFormatError("bad dimensions in tiny blob header")
    if len(data) != HEADER_BYTES + 4 * N_THETA + 2 * n_w:
        raise TinyFormatError(f"blob is {len(data)} bytes, header says {HEADER_BYTES + 4 * N_THETA + 2 * n_w}")
    theta = np.frombuffer(data, "<f4", N_THETA, HEADER_BYTES).astype(np.float64)
    flat = np.frombuffer(data, "<f2", n_w, HEADER_BYTES + 4 * N_THETA).astype(np.float64)
    pos = 0

    def take(*shape):
        nonlocal pos
        n = int(np.prod(shape))
        if pos + n > flat.size:
            raise TinyFormatError("tiny blob weights end early")
        out = flat[pos:pos + n].reshape(shape)
        pos += n
        return out

    def block():
        dm = d * mult
        return _Block(take(d, kern), take(d), take(d), take(d), take(dm, d), take(dm), take(d, dm), take(d), take(d))

    emb, proj_w, proj_b = take(vocab, e), take(d, e), take(d)
    tok = [block() for _ in range(n_tok)]
    dur_w, dur_b, pos_w, pos_b = take(d), float(take(1)[0]), take(d, 3), take(d)
    frm = [block() for _ in range(n_frm)]
    head_w, head_b = take(N_OUT, d), take(N_OUT)
    if pos != flat.size:
        raise TinyFormatError(f"tiny blob has {flat.size - pos} unused weights")
    if not np.all(np.isfinite(flat)) or not np.all(np.isfinite(theta)):
        raise TinyFormatError("tiny blob holds non-finite weights")
    synth = SynthParams(theta, bool(flags & FLAG_MINPHASE), bool(flags & FLAG_MP_NOCLAMP), hb, nb, nfft)
    return TinyWeights(vocab, e, d, kern, mult, emb, proj_w, proj_b, tok, dur_w, dur_b, pos_w, pos_b, frm,
                       head_w, head_b, synth)


def _block(b: _Block, x: np.ndarray) -> np.ndarray:
    """x [T, d]: depthwise conv (zero padding, as torch's padding=k//2) -> LayerNorm -> MLP (GELU), gated residual."""
    k = b.dw_w.shape[1]
    t = x.shape[0]
    xp = np.concatenate([np.zeros((k // 2, x.shape[1])), x, np.zeros((k // 2, x.shape[1]))], 0)
    y = np.zeros_like(x)
    for j in range(k):
        y += xp[j:j + t] * b.dw_w[:, j]
    y += b.dw_b
    y = nano_dsp._layernorm(y, b.n_w, b.n_b)
    y = nano_dsp._gelu(y @ b.p1_w.T + b.p1_b) @ b.p2_w.T + b.p2_b
    return x + b.gamma * y


def durations(w: TinyWeights, ids, length_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """ids [N] -> (token states [N, d], frames per phoneme [N] int64): round half to even, at least 1."""
    ids = np.asarray(ids, dtype=np.int64)
    if ids.ndim != 1 or ids.size == 0:
        raise ValueError("tiny: need a non-empty 1-D phoneme id sequence")
    if ids.min() < 0 or ids.max() >= w.vocab:
        raise ValueError(f"tiny: phoneme id out of range [0, {w.vocab})")
    x = w.emb[ids] @ w.proj_w.T + w.proj_b
    for b in w.tok:
        x = _block(b, x)
    logd = x @ w.dur_w + w.dur_b
    dur = np.maximum(np.round(np.expm1(logd) * length_scale), 1.0).astype(np.int64)
    return x, dur


def controls(w: TinyWeights, x: np.ndarray, dur: np.ndarray) -> np.ndarray:
    """Token states [N, d] and durations [N] -> synth controls [T, 66] (T = dur.sum())."""
    idx = np.repeat(np.arange(dur.size), dur)
    start = np.cumsum(dur) - dur
    pos = np.arange(idx.size) - start[idx]
    dd = dur[idx].astype(np.float64)
    a = (pos + 0.5) / dd
    pf = np.stack([a, 1.0 - a, np.log(dd) / 3.0], 1)
    h = x[idx] + pf @ w.pos_w.T + w.pos_b
    for b in w.frm:
        h = _block(b, h)
    return h @ w.head_w.T + w.head_b


def render_controls(sp: SynthParams, h: np.ndarray, seed: int = 7) -> np.ndarray:
    """Controls [T, 66] -> float32 audio, (T - 1) * 256 samples at 24 kHz (nano_dsp's length convention)."""
    return nano_dsp.render_controls(sp, h, seed=seed)


def synthesize_ids(w: TinyWeights, ids, *, length_scale: float = 1.0, seed: int = 7) -> np.ndarray:
    x, dur = durations(w, ids, length_scale)
    if int(dur.sum()) < 2:
        raise ValueError("tiny: need at least 2 frames")
    return render_controls(w.synth, controls(w, x, dur), seed=seed)


def stream_ids(w: TinyWeights, ids, *, length_scale: float = 1.0, seed: int = 7,
               first_chunk_frames: int = 4, chunk_frames: int = 128):
    """synthesize_ids() in chunks: controls for the whole sentence (cheap), then the synth chunk by chunk through
    nano_dsp.ControlStream; the chunks concatenate to synthesize_ids() to float rounding."""
    if first_chunk_frames < 1 or chunk_frames < first_chunk_frames:
        raise ValueError(f"need 1 <= first_chunk_frames <= chunk_frames, got {first_chunk_frames}, {chunk_frames}")
    x, dur = durations(w, ids, length_scale)
    h = controls(w, x, dur)
    t = h.shape[0]
    if t < 2:
        raise ValueError("tiny: need at least 2 frames")
    cs = nano_dsp.ControlStream(w.synth, seed=seed)
    a, size = 0, first_chunk_frames
    while a < t:
        b = min(t, a + size)
        out = cs.push(h[a:b], final=b == t)
        if out.size:
            yield out
        a, size = b, min(chunk_frames, size * 2)


def stored_numbers(w: TinyWeights) -> int:
    """Every number the voice stores: the network's weights plus the synth's phase constants."""
    return w.n_weights + int(w.synth.theta.size)
