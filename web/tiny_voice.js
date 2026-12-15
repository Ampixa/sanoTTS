/*
 * The "tiny" voice runtime in JavaScript: Piper phoneme ids -> per-frame synth controls -> harmonic-plus-noise audio.
 *
 * One-to-one port of pypkg/sanotts/nano_tiny.py (the reference; read its parse_blob docstring for the blob layout).
 * A tiny voice is one small convolutional network (26,435 float16 weights for en-hfc-26k) that predicts phoneme
 * durations and, for every 256-sample frame, the 66 controls of the fixed harmonic-plus-noise synth in nano_dsp.js
 * (log pitch, a voicing logit, a 40-band harmonic and a 24-band noise log envelope). There is no mel and no neural
 * decoder: the controls go straight into nano_dsp.render_controls / ControlStream.
 *
 * The network runs in float64 (as numpy does); matrix products sum in a different order than BLAS, so controls
 * match the reference to ~1e-6, not bit for bit. Durations are rounded half to even (numpy's np.round), which
 * JavaScript's Math.round is not.
 *
 * Text -> ids is the Piper 1.8 espeak path the browser nano voices use (snt_g2p_piper18 + piper_front.js): one id
 * array per Piper sentence, BOS ... EOS, without Piper's interleaved pad id.
 *
 * Two levels:
 *   - parse_blob / durations / controls / synthesize_ids / stream_ids: nano_tiny's functions (seed 7 by default,
 *     output not clipped);
 *   - loadTinyVoice / loadTinyVoiceFromUrl: a playable voice with sanotts.engine's semantics (seed
 *     DEFAULT_NANO_SEED, every piece clipped to [-1, 1], streamed per Piper sentence), the same interface as
 *     nano_piper_voice.js.
 *
 * ES module, no dependencies; browsers and Node >= 18.
 */

import { ControlStream, HOP, SR, N_HARM, _gelu, _layernorm, render_controls } from './nano_dsp.js';
import { DEFAULT_NANO_SEED, NANO_CHUNK_FRAMES, NANO_FIRST_CHUNK_FRAMES } from './nano_piper_voice.js';
import { createPiperFrontend } from './piper_front.js';

export const TINY_MAGIC = 'SNT1';
export const TINY_VERSION = 1;
export const TINY_HEADER_BYTES = 64;
export const N_THETA = 80;
export const N_OUT = 66;
export const FLAG_MINPHASE = 1, FLAG_MP_NOCLAMP = 2;
const KNOWN_FLAGS = FLAG_MINPHASE | FLAG_MP_NOCLAMP;
const THETA_OFFSET = TINY_HEADER_BYTES;
const WEIGHTS_OFFSET = TINY_HEADER_BYTES + 4 * N_THETA;
/** A sentence longer than this many frames (262,144 frames, about 46 minutes) is refused rather than allocated. */
export const MAX_FRAMES = 1 << 18;

/** A blob that is not a valid tiny voice. */
export class TinyFormatError extends Error {
  constructor(message) { super(message); this.name = 'TinyFormatError'; }
}

// --------------------------------------------------------------------------------------------------- blob parsing

function halfToFloat(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

/** Row-major [rows, cols] -> its transpose [cols, rows] (pure re-indexing, for the inner loops). */
function transpose(a, rows, cols) {
  const t = new Float64Array(rows * cols);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) t[c * rows + r] = a[r * cols + c];
  return t;
}

/**
 * tiny_f16.bin (ArrayBuffer / Uint8Array) -> weights. The layout is nano_tiny.parse_blob's (little-endian):
 *   0   char[4] "SNT1"; u16 version (1); u16 header_bytes (64)
 *   8   u16 vocab, e, d, n_tok, n_frm, kern, mult, n_out (66)
 *   24  u16 harm_bands, noise_bands, noise_fft, flags (bit 0 minimum phase, bit 1 min phase from the unclamped
 *       envelope)
 *   32  u32 n_weights; f32 reserved; 24 zero bytes
 *   64  f32[80] theta (harmonic phase constants)
 *   384 f16[n_weights]: emb [vocab, e]; proj.w [d, e]; proj.b [d]; n_tok token blocks; dur.w [d]; dur.b [1];
 *       pos.w [d, 3]; pos.b [d]; n_frm frame blocks; head.w [66, d]; head.b [66].
 *       A block: dw.w [d, kern]; dw.b [d]; norm.w [d]; norm.b [d]; p1.w [d*mult, d]; p1.b [d*mult];
 *       p2.w [d, d*mult]; p2.b [d]; gamma [d].
 * Throws TinyFormatError on anything else. Every weight is widened to float64 (as nano_tiny does).
 */
export function parse_blob(data) {
  let u8;
  if (data instanceof Uint8Array) u8 = data;
  else if (data instanceof ArrayBuffer) u8 = new Uint8Array(data);
  else if (ArrayBuffer.isView(data)) u8 = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  else throw new TinyFormatError('tiny: blob must be an ArrayBuffer or a typed array');
  if (u8.length < WEIGHTS_OFFSET) {
    throw new TinyFormatError(`tiny: blob is ${u8.length} bytes, shorter than the ${WEIGHTS_OFFSET}-byte header + theta`);
  }
  const magic = String.fromCharCode(u8[0], u8[1], u8[2], u8[3]);
  if (magic !== TINY_MAGIC) throw new TinyFormatError(`tiny: not a tiny voice blob (magic ${JSON.stringify(magic)}, expected "${TINY_MAGIC}")`);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const u16 = (o) => dv.getUint16(o, true);
  const version = u16(4), hdr = u16(6);
  if (version !== TINY_VERSION || hdr !== TINY_HEADER_BYTES) {
    throw new TinyFormatError(`tiny: unsupported blob version ${version} / header ${hdr} (this runtime reads version ${TINY_VERSION}, header ${TINY_HEADER_BYTES})`);
  }
  const [vocab, e, d, nTok, nFrm, kern, mult, nOut] = [8, 10, 12, 14, 16, 18, 20, 22].map(u16);
  const [hb, nb, nfft, flags] = [24, 26, 28, 30].map(u16);
  const nW = dv.getUint32(32, true);
  if (nOut !== N_OUT || hb + nb + 2 !== N_OUT) {
    throw new TinyFormatError(`tiny: unexpected output size ${nOut} (${hb} harmonic + ${nb} noise bands + 2, expected ${N_OUT})`);
  }
  if (kern % 2 !== 1 || Math.min(vocab, e, d, kern, mult) < 1) {
    throw new TinyFormatError(`tiny: bad dimensions in blob header (vocab ${vocab}, e ${e}, d ${d}, kern ${kern}, mult ${mult})`);
  }
  if (hb < 2 || nb < 2) throw new TinyFormatError(`tiny: need at least 2 harmonic and 2 noise bands, got ${hb} and ${nb}`);
  if (nfft < HOP || nfft % HOP || (nfft / 2) & (nfft / 2 - 1)) {
    throw new TinyFormatError(`tiny: noise_fft ${nfft} must be a power-of-two multiple of the ${HOP}-sample hop`);
  }
  if (flags & ~KNOWN_FLAGS) throw new TinyFormatError(`tiny: unknown flag bits 0x${(flags & ~KNOWN_FLAGS).toString(16)} in blob header`);
  for (let i = 40; i < TINY_HEADER_BYTES; i++) {
    if (u8[i] !== 0) throw new TinyFormatError(`tiny: reserved header byte ${i} is ${u8[i]}, must be 0`);
  }
  const want = WEIGHTS_OFFSET + 2 * nW;
  if (u8.length !== want) throw new TinyFormatError(`tiny: blob is ${u8.length} bytes, header says ${want}`);
  const block = d * kern + 3 * d + 2 * d * mult * d + d * mult + 2 * d;
  const expect = vocab * e + d * e + d + nTok * block + d + 1 + 3 * d + d + nFrm * block + N_OUT * d + N_OUT;
  if (expect !== nW) throw new TinyFormatError(`tiny: header dimensions need ${expect} weights, header n_weights says ${nW}`);

  const theta = new Float64Array(N_THETA);
  for (let i = 0; i < N_THETA; i++) theta[i] = dv.getFloat32(THETA_OFFSET + 4 * i, true);
  const flat = new Float64Array(nW);
  for (let i = 0; i < nW; i++) flat[i] = halfToFloat(u16(WEIGHTS_OFFSET + 2 * i));
  for (let i = 0; i < nW; i++) if (!Number.isFinite(flat[i])) throw new TinyFormatError(`tiny: weight ${i} is not finite`);
  for (let i = 0; i < N_THETA; i++) if (!Number.isFinite(theta[i])) throw new TinyFormatError(`tiny: theta ${i} is not finite`);

  let pos = 0;
  const take = (n) => { const out = flat.subarray(pos, pos + n); pos += n; return out; };
  const dm = d * mult;
  const takeBlock = () => {
    const b = { dw_w: take(d * kern), dw_b: take(d), n_w: take(d), n_b: take(d), p1_w: take(dm * d), p1_b: take(dm),
      p2_w: take(d * dm), p2_b: take(d), gamma: take(d) };
    b.p1_t = transpose(b.p1_w, dm, d); // [d, dm]
    b.p2_t = transpose(b.p2_w, d, dm); // [dm, d]
    return b;
  };
  const emb = take(vocab * e), proj_w = take(d * e), proj_b = take(d);
  const tok = Array.from({ length: nTok }, takeBlock);
  const dur_w = take(d), dur_b = take(1)[0], pos_w = take(3 * d), pos_b = take(d);
  const frm = Array.from({ length: nFrm }, takeBlock);
  const head_w = take(N_OUT * d), head_b = take(N_OUT);
  if (pos !== nW) throw new TinyFormatError(`tiny: internal layout error, read ${pos} of ${nW} weights`);
  const synth = { theta: { data: theta }, minphase: Boolean(flags & FLAG_MINPHASE),
    mp_noclamp: Boolean(flags & FLAG_MP_NOCLAMP), harm_bands: hb, noise_bands: nb, noise_fft: nfft };
  if (N_THETA !== N_HARM) throw new TinyFormatError(`tiny: synth has ${N_HARM} harmonics, blob ${N_THETA} phase constants`);
  return { vocab, e, d, kern, mult, emb, proj_w, proj_b, tok, dur_w, dur_b, pos_w, pos_b, frm, head_w, head_b,
    proj_t: transpose(proj_w, d, e), head_t: transpose(head_w, N_OUT, d), synth, n_weights: nW };
}

/** Every number the voice stores: the network's weights plus the synth's phase constants. */
export function stored_numbers(w) { return w.n_weights + w.synth.theta.data.length; }

// ------------------------------------------------------------------------------------------------------- network

/** x [T, inDim] row-major, wT [inDim, outDim] (the transposed torch weight), b [outDim] -> x @ W.T + b. */
function linear(x, T, inDim, wT, b, outDim) {
  const out = new Float64Array(T * outDim);
  for (let t = 0; t < T; t++) {
    const o = t * outDim, xi = t * inDim;
    for (let i = 0; i < inDim; i++) {
      const v = x[xi + i], r = i * outDim;
      for (let j = 0; j < outDim; j++) out[o + j] += v * wT[r + j];
    }
    for (let j = 0; j < outDim; j++) out[o + j] += b[j];
  }
  return out;
}

/** x [T, d]: depthwise conv (zero padding, as torch's padding=k//2) -> LayerNorm -> MLP (GELU), gated residual. */
function block(w, b, x, T) {
  const d = w.d, k = w.kern, half = k >> 1, dm = d * w.mult;
  const y = new Float64Array(T * d);
  for (let j = 0; j < k; j++) { // y += xp[j:j + T] * dw_w[:, j], tap by tap like the reference
    for (let t = 0; t < T; t++) {
      const src = t + j - half;
      if (src < 0 || src >= T) continue; // the zero padding contributes exactly 0
      const o = t * d, xi = src * d;
      for (let c = 0; c < d; c++) y[o + c] += x[xi + c] * b.dw_w[c * k + j];
    }
  }
  for (let t = 0; t < T; t++) for (let c = 0; c < d; c++) y[t * d + c] += b.dw_b[c];
  const n = _layernorm(y, T, d, b.n_w, b.n_b);
  const h = _gelu(linear(n, T, d, b.p1_t, b.p1_b, dm));
  const z = linear(h, T, dm, b.p2_t, b.p2_b, d);
  const out = new Float64Array(T * d);
  for (let t = 0; t < T; t++) for (let c = 0; c < d; c++) out[t * d + c] = x[t * d + c] + b.gamma[c] * z[t * d + c];
  return out;
}

/** numpy's np.round: round half to even (Math.round rounds half up). */
export function roundHalfEven(v) {
  const f = Math.floor(v), r = v - f; // exact for any double of magnitude below 2^52
  if (r < 0.5) return f;
  if (r > 0.5) return f + 1;
  return f % 2 === 0 ? f : f + 1;
}

function checkIds(w, ids) {
  let arr;
  try { arr = Array.from(ids, (v) => (typeof v === 'bigint' ? Number(v) : v)); }
  catch (err) { throw new TypeError(`tiny: phoneme ids must be an iterable of integers (${err.message})`); }
  if (!arr.length) throw new RangeError('tiny: need a non-empty phoneme id sequence');
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (!Number.isInteger(v)) throw new TypeError(`tiny: phoneme id ${i} is ${v}, not an integer`);
    if (v < 0 || v >= w.vocab) throw new RangeError(`tiny: phoneme id ${v} at position ${i} is out of range [0, ${w.vocab})`);
  }
  return arr;
}

function checkScale(lengthScale) {
  if (typeof lengthScale !== 'number' || !(lengthScale > 0) || !Number.isFinite(lengthScale)) {
    throw new RangeError(`tiny: length scale must be a positive finite number, got ${lengthScale}`);
  }
}

/**
 * ids [N] -> { x: token states [N, d] (Float64Array), logd [N] (Float64Array), dur [N] (Int32Array) }.
 * Frames per phoneme: max(1, round_half_even(expm1(logd) * lengthScale)), as nano_tiny.durations.
 */
export function durations(w, ids, lengthScale = 1.0) {
  checkScale(lengthScale);
  const arr = checkIds(w, ids), N = arr.length, d = w.d, e = w.e;
  const xe = new Float64Array(N * e);
  for (let i = 0; i < N; i++) xe.set(w.emb.subarray(arr[i] * e, arr[i] * e + e), i * e);
  let x = linear(xe, N, e, w.proj_t, w.proj_b, d);
  for (const b of w.tok) x = block(w, b, x, N);
  const logd = new Float64Array(N), dur = new Int32Array(N);
  let total = 0;
  for (let i = 0; i < N; i++) {
    let s = 0.0;
    for (let c = 0; c < d; c++) s += x[i * d + c] * w.dur_w[c];
    logd[i] = s + w.dur_b;
    const v = Math.max(roundHalfEven(Math.expm1(logd[i]) * lengthScale), 1);
    if (!Number.isFinite(v) || v > MAX_FRAMES) {
      throw new RangeError(`tiny: phoneme ${i} gets ${v} frames (log duration ${logd[i]}); refusing to render`);
    }
    dur[i] = v;
    total += v;
  }
  if (total > MAX_FRAMES) throw new RangeError(`tiny: ${total} frames is more than the ${MAX_FRAMES}-frame limit; split the text`);
  return { x, logd, dur };
}

/** Token states [N, d] and durations [N] -> synth controls { data [T, 66] (Float64Array), rows: T }. */
export function controls(w, x, dur) {
  const N = dur.length, d = w.d;
  if (x.length !== N * d) throw new RangeError(`tiny: token states hold ${x.length} values, need ${N} x ${d}`);
  let T = 0;
  for (let i = 0; i < N; i++) {
    if (!Number.isInteger(dur[i]) || dur[i] < 1) throw new RangeError(`tiny: duration ${i} is ${dur[i]}, need an integer >= 1`);
    T += dur[i];
  }
  if (T > MAX_FRAMES) throw new RangeError(`tiny: ${T} frames is more than the ${MAX_FRAMES}-frame limit`);
  let h = new Float64Array(T * d);
  for (let i = 0, f = 0; i < N; i++) {
    const n = dur[i], dd = n, lg = Math.log(dd) / 3.0;
    for (let p = 0; p < n; p++, f++) {
      const a = (p + 0.5) / dd, b = 1.0 - a, o = f * d, xi = i * d;
      for (let c = 0; c < d; c++) {
        const pw = c * 3; // pf @ pos_w.T, pos_w [d, 3]
        h[o + c] = x[xi + c] + (a * w.pos_w[pw] + b * w.pos_w[pw + 1] + lg * w.pos_w[pw + 2]) + w.pos_b[c];
      }
    }
  }
  for (const b of w.frm) h = block(w, b, h, T);
  return { data: linear(h, T, d, w.head_t, w.head_b, N_OUT), rows: T };
}

function checkSeed(seed) {
  if (typeof seed === 'bigint') {
    if (seed < 0n || seed >= 1n << 64n) throw new RangeError(`tiny: seed ${seed} is outside [0, 2^64)`);
    return;
  }
  if (!Number.isSafeInteger(seed) || seed < 0) throw new RangeError(`tiny: seed must be a non-negative safe integer or a BigInt, got ${seed}`);
}

function checkControls(h) {
  for (let i = 0; i < h.data.length; i++) {
    if (!Number.isFinite(h.data[i])) throw new RangeError(`tiny: control ${i % N_OUT} of frame ${Math.floor(i / N_OUT)} is not finite`);
  }
}

/** ids -> Float32Array at 24 kHz, (frames - 1) * 256 samples, not clipped (nano_tiny.synthesize_ids). */
export function synthesize_ids(w, ids, { lengthScale = 1.0, seed = 7 } = {}) {
  checkSeed(seed);
  const { x, dur } = durations(w, ids, lengthScale);
  const h = controls(w, x, dur);
  if (h.rows < 2) throw new RangeError('tiny: need at least 2 frames');
  checkControls(h);
  return render_controls(w.synth, h, seed);
}

/**
 * synthesize_ids() in pieces (nano_tiny.stream_ids): controls for the whole sentence (cheap), then the synth chunk
 * by chunk through nano_dsp.ControlStream (first `firstChunkFrames` frames, doubling up to `chunkFrames`). The
 * pieces concatenate to synthesize_ids() to float rounding. Yields non-empty Float32Arrays.
 */
export function* stream_ids(w, ids, { lengthScale = 1.0, seed = 7, firstChunkFrames = 4, chunkFrames = 128 } = {}) {
  if (!Number.isInteger(firstChunkFrames) || !Number.isInteger(chunkFrames) || firstChunkFrames < 1 || chunkFrames < firstChunkFrames) {
    throw new RangeError(`tiny: need integers 1 <= firstChunkFrames <= chunkFrames, got ${firstChunkFrames}, ${chunkFrames}`);
  }
  checkSeed(seed);
  const { x, dur } = durations(w, ids, lengthScale);
  const h = controls(w, x, dur), T = h.rows;
  if (T < 2) throw new RangeError('tiny: need at least 2 frames');
  checkControls(h);
  const cs = new ControlStream(w.synth, seed);
  for (let a = 0, size = firstChunkFrames; a < T; size = Math.min(chunkFrames, size * 2)) {
    const b = Math.min(T, a + size);
    const out = cs.push({ data: h.data.subarray(a * N_OUT, b * N_OUT), rows: b - a }, b === T);
    if (out.length) yield out;
    a = b;
  }
}

// ------------------------------------------------------------------------------------------------------- sha-256

const K256 = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

/**
 * Plain-JS SHA-256 (FIPS 180-4), hex. Used only where WebCrypto is unavailable (a browser page on an insecure
 * http:// origin has no crypto.subtle), so the weights are verified everywhere instead of only where it is easy.
 */
export function sha256HexSync(bytes) {
  const n = bytes.length, total = ((n + 9 + 63) >> 6) << 6;
  const m = new Uint8Array(total);
  m.set(bytes);
  m[n] = 0x80;
  const bits = n * 8, dv = new DataView(m.buffer);
  dv.setUint32(total - 8, Math.floor(bits / 2 ** 32), false);
  dv.setUint32(total - 4, bits >>> 0, false);
  const H = new Uint32Array([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);
  const W = new Uint32Array(64);
  const rotr = (x, r) => (x >>> r) | (x << (32 - r));
  for (let off = 0; off < total; off += 64) {
    for (let i = 0; i < 16; i++) W[i] = dv.getUint32(off + 4 * i, false);
    for (let i = 16; i < 64; i++) {
      const s0 = rotr(W[i - 15], 7) ^ rotr(W[i - 15], 18) ^ (W[i - 15] >>> 3);
      const s1 = rotr(W[i - 2], 17) ^ rotr(W[i - 2], 19) ^ (W[i - 2] >>> 10);
      W[i] = (W[i - 16] + s0 + W[i - 7] + s1) >>> 0;
    }
    let [a, b, c, d, e, f, g, h] = H;
    for (let i = 0; i < 64; i++) {
      const t1 = (h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K256[i] + W[i]) >>> 0;
      const t2 = ((rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) >>> 0;
      h = g; g = f; f = e; e = (d + t1) >>> 0; d = c; c = b; b = a; a = (t1 + t2) >>> 0;
    }
    H[0] += a; H[1] += b; H[2] += c; H[3] += d; H[4] += e; H[5] += f; H[6] += g; H[7] += h;
  }
  return Array.from(H, (v) => v.toString(16).padStart(8, '0')).join('');
}

/** SHA-256 hex via WebCrypto (browsers on secure origins, Node >= 19 global, Node 18 node:crypto), else plain JS. */
export async function sha256Hex(bytes) {
  let subtle = globalThis.crypto && globalThis.crypto.subtle;
  if (!subtle && typeof process === 'object' && process.versions && process.versions.node) {
    subtle = (await import('node:crypto')).webcrypto.subtle;
  }
  if (!subtle) return sha256HexSync(bytes);
  const digest = await subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

// --------------------------------------------------------------------------------------------------------- voice

/** True for a meta.json this module can play (runtime "tiny" on the Piper espeak front). */
export function isTinyMeta(meta) {
  return !!meta && meta.runtime === 'tiny' && typeof meta.model === 'string' && !!meta.frontend
    && meta.frontend.type === 'piper-espeak';
}

function checkMeta(meta) {
  if (!isTinyMeta(meta)) throw new Error('tiny voice: meta.json is not a runtime "tiny" voice with a piper-espeak frontend');
  if (!Number.isInteger(meta.model_bytes)) throw new Error('tiny voice: meta.json lacks an integer model_bytes');
  if (typeof meta.model_sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(meta.model_sha256)) {
    throw new Error('tiny voice: meta.json lacks a model_sha256 (64 lowercase hex digits)');
  }
  if (!meta.frontend.phoneme_config || !meta.frontend.espeak_voice) {
    throw new Error('tiny voice: meta.json frontend needs phoneme_config and espeak_voice');
  }
  if (meta.sample_rate !== undefined && meta.sample_rate !== SR) {
    throw new Error(`tiny voice: meta.json sample_rate ${meta.sample_rate}, this synth renders ${SR} Hz`);
  }
  if (meta.hop !== undefined && meta.hop !== HOP) throw new Error(`tiny voice: meta.json hop ${meta.hop}, this synth uses ${HOP}`);
}

/** Cross-check meta.json against the parsed blob: a disagreement means a mixed-up or edited package. */
function checkMetaAgainstBlob(meta, w) {
  const bad = [];
  if (meta.vocab_size !== undefined && meta.vocab_size !== w.vocab) bad.push(`vocab_size ${meta.vocab_size} != blob ${w.vocab}`);
  if (meta.params !== undefined && meta.params !== w.n_weights) bad.push(`params ${meta.params} != blob ${w.n_weights}`);
  if (meta.stored_numbers !== undefined && meta.stored_numbers !== stored_numbers(w)) {
    bad.push(`stored_numbers ${meta.stored_numbers} != blob ${stored_numbers(w)}`);
  }
  const s = meta.synth;
  if (s) {
    for (const [k, v] of [['harm_bands', w.synth.harm_bands], ['noise_bands', w.synth.noise_bands],
      ['noise_fft', w.synth.noise_fft], ['minphase', w.synth.minphase], ['mp_noclamp', w.synth.mp_noclamp]]) {
      if (s[k] !== undefined && s[k] !== v) bad.push(`synth.${k} ${s[k]} != blob ${v}`);
    }
  }
  if (bad.length) throw new Error(`tiny voice: meta.json disagrees with ${meta.model}: ${bad.join('; ')}`);
}

/**
 * Build a playable tiny voice.
 *   meta     the voice's parsed meta.json (runtime "tiny")
 *   readFile async (fileName) -> Uint8Array, a file of the same voice folder
 *   g2p      an instantiated snt_g2p_piper18 Emscripten module (SaanoG2PPiper18); optional if only ids are spoken
 * The model blob is checked against meta.json's model_bytes and model_sha256 before it is parsed.
 */
export async function loadTinyVoice({ meta, readFile, g2p = null }) {
  checkMeta(meta);
  if (typeof readFile !== 'function') throw new TypeError('tiny voice: readFile(fileName) is required');
  if (g2p !== null && typeof g2p.cwrap !== 'function') throw new TypeError('tiny voice: g2p must be a snt_g2p_piper18 module');
  const [model, cfg] = await Promise.all([readFile(meta.model), g2p ? readFile(meta.frontend.phoneme_config) : null]);
  if (!(model instanceof Uint8Array)) throw new TypeError(`tiny voice: readFile(${meta.model}) did not return a Uint8Array`);
  if (model.length !== meta.model_bytes) {
    throw new Error(`tiny voice: ${meta.model} is ${model.length} bytes, meta.json says ${meta.model_bytes}`);
  }
  const got = await sha256Hex(model);
  if (got !== meta.model_sha256) {
    throw new Error(`tiny voice: ${meta.model} sha256 ${got} != meta.json ${meta.model_sha256} (corrupt or tampered package)`);
  }
  const weights = parse_blob(model);
  checkMetaAgainstBlob(meta, weights);
  const sampleRate = SR;

  let front = null, setVoice = null;
  const espeakVoice = meta.frontend.espeak_voice, slot = Number(meta.frontend.g2p_voice_slot ?? 0);
  if (g2p) {
    let config;
    try { config = JSON.parse(new TextDecoder().decode(cfg)); }
    catch (err) { throw new Error(`tiny voice: ${meta.frontend.phoneme_config} is not valid JSON (${err.message})`); }
    if (typeof g2p._snt_g2p_init === 'function') {
      const rc = g2p._snt_g2p_init();
      if (rc !== 0) throw new Error(`tiny voice: snt_g2p_init failed (${rc})`);
    }
    setVoice = g2p.cwrap('snt_g2p_set_voice', 'number', ['string', 'number']);
    front = createPiperFrontend({ module: g2p, config });
  }

  /** Piper's sentences of `text` -> one id array per sentence (pads removed, BOS ... EOS). */
  function sentences(text) {
    if (!front) throw new Error('tiny voice: loaded without a g2p module, so it can only speak phoneme ids');
    const rc = setVoice(espeakVoice, slot); // the g2p module may be shared with other voices: select ours each time
    if (rc !== 0) throw new Error(`tiny voice: snt_g2p_set_voice("${espeakVoice}", ${slot}) failed (${rc})`);
    return front.sentences(text);
  }

  const engineOpts = ({ seed = DEFAULT_NANO_SEED, lengthScale = 1.0, firstChunkFrames = NANO_FIRST_CHUNK_FRAMES,
    chunkFrames = NANO_CHUNK_FRAMES } = {}) => ({ seed, lengthScale, firstChunkFrames, chunkFrames });

  /** Engine.synthesize_ids_stream: ids -> clipped Float32Array pieces. */
  function* streamIds(ids, opts = {}) {
    for (const piece of stream_ids(weights, ids, engineOpts(opts))) {
      for (let i = 0; i < piece.length; i++) piece[i] = Math.min(1, Math.max(-1, piece[i]));
      yield piece;
    }
  }

  /** Engine.synthesize_ids: ids -> one clipped Float32Array. */
  function synthesizeIds(ids, opts = {}) {
    const { seed, lengthScale } = engineOpts(opts);
    const out = synthesize_ids(weights, ids, { seed, lengthScale });
    for (let i = 0; i < out.length; i++) out[i] = Math.min(1, Math.max(-1, out[i]));
    return out;
  }

  /** Engine.synthesize_stream: text -> pieces, sentence by sentence ({ samples, sentence, sentences, ids }). */
  function* stream(text, opts = {}) {
    const all = sentences(text);
    for (let s = 0; s < all.length; s++) {
      for (const samples of streamIds(all[s], opts)) yield { samples, sentence: s, sentences: all.length, ids: all[s] };
    }
  }

  /** The stream concatenated (Engine.synthesize). */
  function synthesize(text, opts = {}) {
    const parts = [];
    let n = 0, ids = 0, last = -1;
    for (const p of stream(text, opts)) {
      parts.push(p.samples); n += p.samples.length;
      if (p.sentence !== last) { ids += p.ids.length; last = p.sentence; }
    }
    const samples = new Float32Array(n);
    let o = 0;
    for (const p of parts) { samples.set(p, o); o += p.length; }
    return { samples, sampleRate, phonemeCount: ids };
  }

  return { meta, sampleRate, weights, sentences, streamIds, synthesizeIds, stream, synthesize,
    dispose() { if (front) front.dispose(); } };
}

/**
 * Fetch a tiny voice folder (meta.json, the model blob, the Piper phoneme config) from `baseUrl` and load it.
 * fetchImpl defaults to the global fetch (browsers, Node >= 18).
 */
export async function loadTinyVoiceFromUrl(baseUrl, { g2p = null, fetchImpl = globalThis.fetch } = {}) {
  if (typeof fetchImpl !== 'function') throw new TypeError('tiny voice: no fetch() available; pass fetchImpl');
  const base = String(baseUrl).endsWith('/') ? String(baseUrl) : `${baseUrl}/`;
  const get = async (name) => {
    const r = await fetchImpl(base + name);
    if (!r.ok) throw new Error(`tiny voice: fetching ${base + name} failed: HTTP ${r.status}`);
    return new Uint8Array(await r.arrayBuffer());
  };
  let meta;
  try { meta = JSON.parse(new TextDecoder().decode(await get('meta.json'))); }
  catch (err) { throw new Error(`tiny voice: ${base}meta.json: ${err.message}`); }
  return loadTinyVoice({ meta, g2p, readFile: get });
}
