/*
 * Harmonic-plus-noise ("DSP") decoder for nano voices: mel-100 -> 24 kHz audio.
 *
 * One-to-one JavaScript port of pypkg/sanotts/nano_dsp.py (same function names, same arithmetic order, float32
 * rounding emulated with Math.fround wherever the Python code computes in float32, float64 elsewhere). ES module,
 * no dependencies; runs in browsers and in Node >= 18.
 *
 * Layout conventions (the only intentional difference from the Python API):
 *   - a mel input is channel-major [100, T] (Float32Array or Float64Array of 100 * T), exactly numpy's C order of
 *     the Python [100, T] array;
 *   - every per-frame array is frame-major: controls [n, 66], amp / th [t, 80], env [t, n_bins], white noise and
 *     OLA spectra [count, n_bins] (Python returns env and the noise spectra as [n_bins, t]).
 *   - complex arrays are split into { re, im } Float64Arrays.
 *
 * Weights: DspWeights.load_npz(bytes) parses the voice's dsp_decoder.npz directly (zip of .npy, stored or
 * deflated; float16/float32/float64/int64 arrays). Deflated members use DecompressionStream('deflate-raw'),
 * available in current browsers and Node >= 18; no build-time conversion is needed.
 *
 * stream_local drives the nano duration/acoustic front end (web/nano_front.js) into DspStream; only its
 * prefix_ids === null form is ported (the whole-text path the Piper-front voices use, one call per sentence).
 *
 * render_controls / ControlStream are the synth alone, fed per-frame controls [T, 66] instead of a mel: render()
 * is control network + render_controls(). The tiny voices (web/tiny_voice.js) predict the controls themselves.
 */

import { acoustic_frames, acoustic_halo_frames, acoustic_plan, duration_forward } from './nano_front.js';

export const SR = 24000, HOP = 256, N_FFT = 1024;
export const N_HARM = 80, HARM_BANDS = 40, NOISE_BANDS = 24;
export const F0_REF = 200.0, F0_SCALE = 0.5, MEL_MEAN = -4.0, MEL_STD = 4.0;
export const N_BINS = (N_FFT >> 1) + 1;
export const TABLE_LINEAR = false;
export const TABLE = 1024;
export const WHITE_CACHE_FRAMES = 4096;
const N_MEL = 100;
const TWO_PI = 2.0 * Math.PI;
const fround = Math.fround;

// ---------------------------------------------------------------------------------------------- npz / npy loader

function halfToFloat(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

function parseNpy(bytes, name) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (u8.length < 10 || u8[0] !== 0x93 || String.fromCharCode(...u8.subarray(1, 6)) !== 'NUMPY') {
    throw new Error(`nano_dsp: ${name}: not an .npy array`);
  }
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const major = u8[6];
  let hlen, hstart;
  if (major === 1) { hlen = dv.getUint16(8, true); hstart = 10; }
  else if (major === 2 || major === 3) { hlen = dv.getUint32(8, true); hstart = 12; }
  else throw new Error(`nano_dsp: ${name}: unsupported .npy version ${major}`);
  const header = new TextDecoder('latin1').decode(u8.subarray(hstart, hstart + hlen));
  const descr = /'descr':\s*'([^']+)'/.exec(header);
  const fortran = /'fortran_order':\s*(True|False)/.exec(header);
  const shapeM = /'shape':\s*\(([^)]*)\)/.exec(header);
  if (!descr || !fortran || !shapeM) throw new Error(`nano_dsp: ${name}: malformed .npy header ${header}`);
  if (fortran[1] === 'True') throw new Error(`nano_dsp: ${name}: Fortran-ordered arrays are not supported`);
  const shape = shapeM[1].split(',').map((v) => v.trim()).filter((v) => v.length).map(Number);
  const count = shape.reduce((a, b) => a * b, 1);
  const off = hstart + hlen;
  const d = descr[1];
  const need = { '<f2': 2, '<f4': 4, '<f8': 8, '<i8': 8, '<i4': 4, '|u1': 1, '|b1': 1 }[d];
  if (!need) throw new Error(`nano_dsp: ${name}: unsupported dtype ${d}`);
  if (u8.length < off + count * need) throw new Error(`nano_dsp: ${name}: truncated array data`);
  let data;
  if (d === '<f2' || d === '<f4' || d === '<f8') {
    data = new Float64Array(count); // weights are computed in float64 after loading, as DspWeights.load_npz
    for (let i = 0; i < count; i++) {
      const p = off + i * need;
      data[i] = d === '<f2' ? halfToFloat(dv.getUint16(p, true)) : d === '<f4' ? dv.getFloat32(p, true) : dv.getFloat64(p, true);
    }
    return { kind: 'f', data, shape };
  }
  data = new Array(count);
  for (let i = 0; i < count; i++) {
    const p = off + i * need;
    if (d === '<i8') {
      const v = dv.getBigInt64(p, true);
      if (v > BigInt(Number.MAX_SAFE_INTEGER) || v < -BigInt(Number.MAX_SAFE_INTEGER)) {
        throw new Error(`nano_dsp: ${name}: int64 value out of the exact Number range`);
      }
      data[i] = Number(v);
    } else if (d === '<i4') data[i] = dv.getInt32(p, true);
    else data[i] = u8[p];
  }
  return { kind: 'i', data, shape };
}

async function inflateRaw(u8) {
  if (typeof DecompressionStream === 'undefined') {
    throw new Error('nano_dsp: deflated npz member but DecompressionStream is unavailable (needs Node >= 18 or a current browser)');
  }
  const ds = new DecompressionStream('deflate-raw');
  const out = new Response(new Blob([u8]).stream().pipeThrough(ds));
  return new Uint8Array(await out.arrayBuffer());
}

/** Parse an .npz (zip of .npy) into { name: { kind, data, shape } }. */
export async function parseNpz(buffer) {
  const u8 = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let eocd = -1;
  for (let i = u8.length - 22; i >= Math.max(0, u8.length - 22 - 65535); i--) {
    if (dv.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
  }
  if (eocd < 0) throw new Error('nano_dsp: npz: end of central directory not found (not a zip file?)');
  let entries = dv.getUint16(eocd + 10, true);
  let cdOff = dv.getUint32(eocd + 16, true);
  if (cdOff === 0xffffffff || entries === 0xffff) {
    const loc = eocd - 20;
    if (loc < 0 || dv.getUint32(loc, true) !== 0x07064b50) throw new Error('nano_dsp: npz: zip64 locator missing');
    const z64 = Number(dv.getBigUint64(loc + 8, true));
    if (dv.getUint32(z64, true) !== 0x06064b50) throw new Error('nano_dsp: npz: zip64 end record missing');
    entries = Number(dv.getBigUint64(z64 + 32, true));
    cdOff = Number(dv.getBigUint64(z64 + 48, true));
  }
  const out = {};
  let p = cdOff;
  for (let e = 0; e < entries; e++) {
    if (dv.getUint32(p, true) !== 0x02014b50) throw new Error('nano_dsp: npz: bad central directory entry');
    const method = dv.getUint16(p + 10, true);
    let csize = dv.getUint32(p + 20, true), usize = dv.getUint32(p + 24, true);
    const nlen = dv.getUint16(p + 28, true), xlen = dv.getUint16(p + 30, true), clen = dv.getUint16(p + 32, true);
    let lho = dv.getUint32(p + 42, true);
    const name = new TextDecoder().decode(u8.subarray(p + 46, p + 46 + nlen));
    let x = p + 46 + nlen;
    const xend = x + xlen;
    while (x + 4 <= xend) {
      const id = dv.getUint16(x, true), sz = dv.getUint16(x + 2, true);
      if (id === 0x0001) {
        let q = x + 4;
        if (usize === 0xffffffff) { usize = Number(dv.getBigUint64(q, true)); q += 8; }
        if (csize === 0xffffffff) { csize = Number(dv.getBigUint64(q, true)); q += 8; }
        if (lho === 0xffffffff) { lho = Number(dv.getBigUint64(q, true)); q += 8; }
      }
      x += 4 + sz;
    }
    p = xend + clen;
    if (dv.getUint32(lho, true) !== 0x04034b50) throw new Error(`nano_dsp: npz: bad local header for ${name}`);
    const start = lho + 30 + dv.getUint16(lho + 26, true) + dv.getUint16(lho + 28, true);
    const raw = u8.subarray(start, start + csize);
    let body;
    if (method === 0) body = raw;
    else if (method === 8) body = await inflateRaw(raw);
    else throw new Error(`nano_dsp: npz: ${name}: unsupported compression method ${method}`);
    if (body.length !== usize) throw new Error(`nano_dsp: npz: ${name}: size ${body.length} != ${usize}`);
    if (!name.endsWith('.npy')) continue;
    out[name.slice(0, -4)] = parseNpy(body, name);
  }
  return out;
}

const BLOCK_KEYS = ['dw_w', 'dw_b', 'n_w', 'n_b', 'p1_w', 'p1_b', 'p2_w', 'p2_b', 'gamma'];

export class DspWeights {
  constructor(inp_w, inp_b, in_left, in_right, blocks, norm_w, norm_b, head_w, head_b, theta, minphase = false,
    harm_bands = HARM_BANDS, noise_bands = NOISE_BANDS, noise_fft = N_FFT, mp_noclamp = false) {
    Object.assign(this, { inp_w, inp_b, in_left, in_right, blocks, norm_w, norm_b, head_w, head_b, theta, minphase,
      harm_bands, noise_bands, noise_fft, mp_noclamp });
    // derived layouts for the inner loops (pure re-indexing of the float64 weights, no arithmetic)
    const [C, cin, k] = inp_w.shape;
    this.C = C;
    this._inp_wm = new Float64Array(k * cin * C); // [k * Cin, Cout], tap-major as _conv_valid's wm
    for (let co = 0; co < C; co++) for (let ci = 0; ci < cin; ci++) for (let j = 0; j < k; j++) {
      this._inp_wm[(j * cin + ci) * C + co] = inp_w.data[(co * cin + ci) * k + j];
    }
    for (const b of blocks) {
      const c2 = b.p1_w.shape[0];
      b._p1t = new Float64Array(C * c2); // [C, 2C] = p1_w.T
      for (let o = 0; o < c2; o++) for (let i = 0; i < C; i++) b._p1t[i * c2 + o] = b.p1_w.data[o * C + i];
      b._p2t = new Float64Array(c2 * C); // [2C, C] = p2_w.T
      for (let o = 0; o < C; o++) for (let i = 0; i < c2; i++) b._p2t[i * C + o] = b.p2_w.data[o * c2 + i];
    }
    const nh = head_w.shape[0];
    this._head_t = new Float64Array(C * nh); // [C, 66] = head_w.T
    for (let o = 0; o < nh; o++) for (let i = 0; i < C; i++) this._head_t[i * nh + o] = head_w.data[o * C + i];
  }

  get left_halo() { return this.in_left + this.blocks.reduce((s, b) => s + b.left, 0); }

  get lookahead() { return this.in_right + this.blocks.reduce((s, b) => s + b.right, 0); }

  static async from_bytes(data) { return DspWeights.load_npz(data); }

  /** bytes: ArrayBuffer / Uint8Array of dsp_decoder.npz. */
  static async load_npz(bytes) {
    const z = await parseNpz(bytes);
    const need = (k) => { if (!(k in z)) throw new Error(`nano_dsp: npz lacks ${k}`); return z[k]; };
    const f = (k) => { const a = need(k); if (a.kind !== 'f') throw new Error(`nano_dsp: ${k} is not float`); return a; };
    const pads = need('pads').data;
    if (pads.length < 2 || pads.length % 2) throw new Error(`nano_dsp: bad pads ${pads}`);
    const n = (pads.length - 2) / 2;
    const blocks = [];
    for (let i = 0; i < n; i++) {
      const b = {};
      for (const k of BLOCK_KEYS) b[k] = f(`b${i}_${k}`);
      b.left = pads[2 + 2 * i];
      b.right = pads[3 + 2 * i];
      blocks.push(b);
    }
    const bands = 'bands' in z ? z.bands.data : [HARM_BANDS, NOISE_BANDS];
    return new DspWeights(f('inp_w'), f('inp_b'), pads[0], pads[1], blocks, f('norm_w'), f('norm_b'), f('head_w'),
      f('head_b'), f('theta'), 'minphase' in z ? Boolean(z.minphase.data[0]) : false, bands[0], bands[1],
      'noise_fft' in z ? z.noise_fft.data[0] : N_FFT, 'mp_noclamp' in z ? Boolean(z.mp_noclamp.data[0]) : false);
  }
}

/** Fetch and parse a voice's dsp_decoder.npz (browser or Node fetch). */
export async function loadDspWeights(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`nano_dsp: fetching ${url} failed: HTTP ${r.status}`);
  return DspWeights.load_npz(new Uint8Array(await r.arrayBuffer()));
}

// --------------------------------------------------------------------------------------------------- math helpers

export function _mel_centres(n, fmax = SR / 2) {
  const mmax = 2595.0 * Math.log10(1.0 + fmax / 700.0);
  const out = new Float64Array(n);
  const div = n - 1;
  const step = div > 0 ? mmax / div : 0; // np.linspace: arange * step + start, last element set to stop
  for (let i = 0; i < n; i++) {
    const m = div > 0 ? (i === n - 1 ? mmax : i * step + 0.0) : 0.0;
    out[i] = 700.0 * (10.0 ** (m / 2595.0) - 1.0);
  }
  return out;
}

/** One-hot specialisation of _interp_bands: weights of the two bands framing freq ({lo, wlo, whi}). */
function interpPos(freq, centres) {
  const n = centres.length;
  const melC = 2595.0 * Math.log10(1.0 + centres[n - 1] / 700.0);
  const melF = 2595.0 * Math.log10(1.0 + Math.max(freq, 0.0) / 700.0);
  const pos = Math.min(Math.max(melF / melC * (n - 1), 0.0), n - 1);
  const lo = Math.min(Math.floor(pos), n - 2);
  return { lo, a: pos - lo };
}

/** logEnv [rows, B] (Float64Array), freqs [rows, K] -> [rows, K], linear in mel (dspdec.interp_bands). */
export function _interp_bands(logEnv, freqs, centres, rows) {
  const B = centres.length, K = freqs.length / rows, out = new Float64Array(rows * K);
  for (let r = 0; r < rows; r++) for (let k = 0; k < K; k++) {
    const { lo, a } = interpPos(freqs[r * K + k], centres);
    out[r * K + k] = logEnv[r * B + lo] * (1.0 - a) + logEnv[r * B + lo + 1] * a;
  }
  return out;
}

/** erf to ~1e-15 (positive series erf(x) = 2/sqrt(pi) e^{-x^2} sum 2^n x^{2n+1} / (2n+1)!!): builds _ERF_VAL. */
function erfSeries(x) {
  const ax = Math.abs(x);
  if (ax === 0) return 0 * x;
  if (ax > 6.5) return x > 0 ? 1.0 : -1.0;
  const x2 = ax * ax;
  let term = ax, sum = ax;
  for (let n = 1; n < 400; n++) {
    term *= (2 * x2) / (2 * n + 1);
    sum += term;
    if (term < sum * 1e-17) break;
  }
  const v = Math.min(1.0, (2 / Math.sqrt(Math.PI)) * Math.exp(-x2) * sum);
  return x < 0 ? -v : v;
}

const _ERF_H = 1e-4;
let _ERF_VAL = null;
function erfTable() {
  if (_ERF_VAL === null) {
    _ERF_VAL = new Float64Array(120002); // erf(k * 1e-4), k in [-60000, 60002)
    for (let i = 0; i < 120002; i++) _ERF_VAL[i] = erfSeries((i - 60000) * _ERF_H);
  }
  return _ERF_VAL;
}

const INV_SQRT2 = 1.0 / Math.sqrt(2.0), INV_ERF_H = 1.0 / _ERF_H;

/** Exact-erf GELU via the same uniform erf table as Python, in place on a Float64Array. */
export function _gelu(x) {
  const E = erfTable();
  for (let k = 0; k < x.length; k++) {
    const v = x[k];
    const u = Math.min(Math.max(v * INV_SQRT2, -6.0), 6.0) * INV_ERF_H + 60000.0;
    const i = Math.trunc(u), f = u - i;
    x[k] = 0.5 * v * (1.0 + E[i] * (1.0 - f) + E[i + 1] * f);
  }
  return x;
}

/** numpy's pairwise sum of a contiguous run (8 accumulators below 128 elements). */
function pairwiseSum(a, off, n) {
  if (n < 8) {
    let res = 0.0;
    for (let i = 0; i < n; i++) res += a[off + i];
    return res;
  }
  if (n <= 128) {
    const r = [a[off], a[off + 1], a[off + 2], a[off + 3], a[off + 4], a[off + 5], a[off + 6], a[off + 7]];
    let i;
    for (i = 8; i < n - (n % 8); i += 8) for (let k = 0; k < 8; k++) r[k] += a[off + i + k];
    let res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[off + i];
    return res;
  }
  let n2 = n >> 1;
  n2 -= n2 % 8;
  return pairwiseSum(a, off, n2) + pairwiseSum(a, off + n2, n - n2);
}

/** x [T, C] row-major -> new [T, C]. */
export function _layernorm(x, T, C, w, b, eps = 1e-5) {
  const out = new Float64Array(T * C), d = new Float64Array(C);
  for (let t = 0; t < T; t++) {
    const o = t * C;
    const mu = pairwiseSum(x, o, C) / C;
    for (let c = 0; c < C; c++) { const v = x[o + c] - mu; d[c] = v * v; }
    const s = Math.sqrt(pairwiseSum(d, 0, C) / C + eps);
    for (let c = 0; c < C; c++) out[o + c] = (x[o + c] - mu) / s * w[c] + b[c];
  }
  return out;
}

// splitmix64 on (hi, lo) uint32 halves, wrapping 64-bit arithmetic with exact 32-bit pieces.
let SM_HI = 0, SM_LO = 0;

function mulHi32(a, b) { // high 32 bits of the unsigned 64-bit product of two uint32
  const a0 = a & 0xffff, a1 = a >>> 16, b0 = b & 0xffff, b1 = b >>> 16;
  const p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
  const mid = (p00 >>> 16) + (p01 & 0xffff) + (p10 & 0xffff);
  return (p11 + (p01 >>> 16) + (p10 >>> 16) + (mid >>> 16)) >>> 0;
}

function mul64(ah, al, bh, bl) {
  SM_HI = (mulHi32(al, bl) + Math.imul(ah, bl) + Math.imul(al, bh)) >>> 0;
  SM_LO = Math.imul(al, bl) >>> 0;
}

function splitmix64HL(hi, lo) { // result in SM_HI, SM_LO
  let l = (lo + 0x7f4a7c15) >>> 0; // + 0x9E3779B97F4A7C15
  let h = (hi + 0x9e3779b9 + (l < (lo >>> 0) ? 1 : 0)) >>> 0;
  // z ^= z >> 30; z *= 0xBF58476D1CE4E5B9
  l = (l ^ ((l >>> 30) | (h << 2))) >>> 0; h = (h ^ (h >>> 30)) >>> 0;
  mul64(h, l, 0xbf58476d, 0x1ce4e5b9); h = SM_HI; l = SM_LO;
  // z ^= z >> 27; z *= 0x94D049BB133111EB
  l = (l ^ ((l >>> 27) | (h << 5))) >>> 0; h = (h ^ (h >>> 27)) >>> 0;
  mul64(h, l, 0x94d049bb, 0x133111eb); h = SM_HI; l = SM_LO;
  // z ^= z >> 31
  SM_LO = (l ^ ((l >>> 31) | (h << 1))) >>> 0;
  SM_HI = (h ^ (h >>> 31)) >>> 0;
}

/** splitmix64 finaliser of a uint64 given as BigInt (reference / tests); returns BigInt. */
export function _splitmix64(x) {
  const v = BigInt.asUintN(64, BigInt(x));
  splitmix64HL(Number(v >> 32n), Number(v & 0xffffffffn));
  return (BigInt(SM_HI) << 32n) | BigInt(SM_LO);
}

/** x [t_in, Cin] row-major, conv weights -> [t_in - k + 1, Cout] (cross-correlation, as torch). */
export function _conv_valid(x, tIn, cin, wm, cout, k, b) { // dense: wm is [k * Cin, Cout] tap-major
  const t = tIn - k + 1, out = new Float64Array(t * cout);
  for (let q = 0; q < t; q++) {
    const o = q * cout;
    for (let j = 0; j < k; j++) for (let ci = 0; ci < cin; ci++) {
      const xv = x[(q + j) * cin + ci];
      if (xv === 0) continue;
      const r = (j * cin + ci) * cout;
      for (let co = 0; co < cout; co++) out[o + co] += xv * wm[r + co];
    }
    for (let co = 0; co < cout; co++) out[o + co] += b[co];
  }
  return out;
}

function convDepthwise(x, tIn, C, w /* [C,1,k] */, k, b) {
  const t = tIn - k + 1, out = new Float64Array(t * C);
  for (let j = 0; j < k; j++) for (let q = 0; q < t; q++) {
    const o = q * C, xi = (q + j) * C;
    for (let c = 0; c < C; c++) out[o + c] += x[xi + c] * w[c * k + j];
  }
  for (let q = 0; q < t; q++) for (let c = 0; c < C; c++) out[q * C + c] += b[c];
  return out;
}

/** Replicate-pad rows only at true utterance edges. Returns { x, n }. */
export function _pad_edges(x, n, C, left, right, atStart, atEnd) {
  const l = atStart && left ? left : 0, r = atEnd && right ? right : 0;
  if (!l && !r) return { x, n };
  const m = n + l + r, out = new Float64Array(m * C);
  for (let i = 0; i < m; i++) {
    const s = Math.min(Math.max(i - l, 0), n - 1);
    out.set(x.subarray(s * C, s * C + C), i * C);
  }
  return { x: out, n: m };
}

/** Frame-major raw mel window [n, 100] -> head outputs { data [n', 66], rows: n' }. */
function controlsFrameMajor(w, melFm, n, atStart, atEnd) {
  let x = new Float64Array(n * N_MEL);
  for (let i = 0; i < x.length; i++) x[i] = (melFm[i] - MEL_MEAN) / MEL_STD;
  const C = w.C;
  let p = _pad_edges(x, n, N_MEL, w.in_left, w.in_right, atStart, atEnd);
  const k0 = w.inp_w.shape[2];
  x = _conv_valid(p.x, p.n, N_MEL, w._inp_wm, C, k0, w.inp_b.data);
  let t = p.n - k0 + 1;
  for (const b of w.blocks) {
    const k = b.dw_w.shape[2];
    const xp = _pad_edges(x, t, C, b.left, b.right, atStart, atEnd);
    let y = convDepthwise(xp.x, xp.n, C, b.dw_w.data, k, b.dw_b.data);
    const ty = xp.n - k + 1;
    const lo = atStart ? 0 : b.left; // the residual input is the centre part of x aligned with y
    y = _layernorm(y, ty, C, b.n_w.data, b.n_b.data);
    const c2 = b.p1_b.data.length;
    const hdn = new Float64Array(ty * c2);
    for (let q = 0; q < ty; q++) {
      const o = q * c2;
      for (let i = 0; i < C; i++) {
        const v = y[q * C + i], r = i * c2;
        for (let j = 0; j < c2; j++) hdn[o + j] += v * b._p1t[r + j];
      }
      for (let j = 0; j < c2; j++) hdn[o + j] += b.p1_b.data[j];
    }
    _gelu(hdn);
    const nx = new Float64Array(ty * C), z = new Float64Array(C);
    for (let q = 0; q < ty; q++) {
      z.fill(0);
      for (let i = 0; i < c2; i++) {
        const v = hdn[q * c2 + i], r = i * C;
        for (let c = 0; c < C; c++) z[c] += v * b._p2t[r + c];
      }
      const ro = (q + lo) * C;
      for (let c = 0; c < C; c++) nx[q * C + c] = x[ro + c] + b.gamma.data[c] * (z[c] + b.p2_b.data[c]);
    }
    x = nx; t = ty;
  }
  const ln = _layernorm(x, t, C, w.norm_w.data, w.norm_b.data);
  const nh = w.head_b.data.length, out = new Float64Array(t * nh);
  for (let q = 0; q < t; q++) {
    const o = q * nh;
    for (let i = 0; i < C; i++) {
      const v = ln[q * C + i], r = i * nh;
      for (let j = 0; j < nh; j++) out[o + j] += v * w._head_t[r + j];
    }
    for (let j = 0; j < nh; j++) out[o + j] += w.head_b.data[j];
  }
  return { data: out, rows: t };
}

/** mel_win channel-major [100, n] -> head outputs { data [n', 66], rows } (Python's controls()). */
export function controls(w, melWin, atStart, atEnd) {
  const n = melWin.length / N_MEL;
  if (!Number.isInteger(n)) throw new Error('nano_dsp.controls: mel length is not a multiple of 100');
  const fm = new Float64Array(n * N_MEL);
  for (let c = 0; c < N_MEL; c++) for (let i = 0; i < n; i++) fm[i * N_MEL + c] = melWin[c * n + i];
  return controlsFrameMajor(w, fm, n, atStart, atEnd);
}

// ------------------------------------------------------------------------------------------------------------ FFT

const _FFT_PLANS = new Map();

/** Real FFT plan of even size n (n / 2 a power of two): complex FFT of n / 2 plus the split step. */
function fftPlan(n) {
  let p = _FFT_PLANS.get(n);
  if (p) return p;
  const h = n >> 1;
  if (h & (h - 1)) throw new Error(`nano_dsp: FFT size ${n} is not a power of two`);
  const rev = new Uint32Array(h);
  let bits = 0;
  while ((1 << bits) < h) bits++;
  for (let i = 0; i < h; i++) {
    let r = 0;
    for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
    rev[i] = r;
  }
  const cosH = new Float64Array(h >> 1 || 1), sinH = new Float64Array(h >> 1 || 1); // e^{-2 pi i k / h}
  for (let k = 0; k < (h >> 1); k++) { cosH[k] = Math.cos(TWO_PI * k / h); sinH[k] = Math.sin(TWO_PI * k / h); }
  const cosN = new Float64Array(h + 1), sinN = new Float64Array(h + 1); // e^{-2 pi i k / n}
  for (let k = 0; k <= h; k++) { cosN[k] = Math.cos(TWO_PI * k / n); sinN[k] = Math.sin(TWO_PI * k / n); }
  p = { n, h, rev, cosH, sinH, cosN, sinN, zr: new Float64Array(h), zi: new Float64Array(h) };
  _FFT_PLANS.set(n, p);
  return p;
}

/** In-place complex FFT of size p.h; sign -1 forward, +1 inverse (unnormalised). */
function cfft(p, re, im, sign) {
  const h = p.h, rev = p.rev;
  for (let i = 0; i < h; i++) {
    const j = rev[i];
    if (j > i) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let size = 2; size <= h; size <<= 1) {
    const half = size >> 1, step = h / size;
    for (let s = 0; s < h; s += size) {
      for (let k = 0; k < half; k++) {
        const wr = p.cosH[k * step], wi = sign * p.sinH[k * step]; // e^{sign 2 pi i k / size}
        const a = s + k, b = a + half;
        const xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr; im[b] = im[a] - xi;
        re[a] += xr; im[a] += xi;
      }
    }
  }
}

/** numpy.fft.irfft(X, n): X given as re/im (n/2 + 1 bins from offset off with stride), imag of DC/Nyquist ignored. */
function irfftInto(n, Xr, Xi, off, stride, out, outOff) {
  const p = fftPlan(n), h = p.h, zr = p.zr, zi = p.zi;
  for (let k = 0; k < h; k++) {
    const ar = Xr[off + k * stride], ai = k === 0 ? 0 : Xi[off + k * stride];
    const br = Xr[off + (h - k) * stride], bi = k === 0 ? 0 : -Xi[off + (h - k) * stride]; // conj(X[h - k])
    const er = ar + br, ei = ai + bi; // even part (x2)
    const dr = ar - br, di = ai - bi; // odd part (x2) before the twiddle e^{+2 pi i k / n}
    const c = p.cosN[k], s = p.sinN[k];
    const or_ = dr * c - di * s, oi = dr * s + di * c;
    zr[k] = er - oi; // Z = E + i O
    zi[k] = ei + or_;
  }
  cfft(p, zr, zi, 1);
  const sc = 1.0 / n;
  for (let k = 0; k < h; k++) { out[outOff + 2 * k] = zr[k] * sc; out[outOff + 2 * k + 1] = zi[k] * sc; }
}

/** numpy.fft.rfft(x, n) -> { re, im } of n/2 + 1 bins. */
function rfft(n, x, xOff) {
  const p = fftPlan(n), h = p.h, zr = new Float64Array(h), zi = new Float64Array(h);
  for (let k = 0; k < h; k++) { zr[k] = x[xOff + 2 * k]; zi[k] = x[xOff + 2 * k + 1]; }
  cfft(p, zr, zi, -1);
  const re = new Float64Array(h + 1), im = new Float64Array(h + 1);
  for (let k = 0; k <= h; k++) {
    const a = k % h, b = (h - k) % h;
    const er = 0.5 * (zr[a] + zr[b]), ei = 0.5 * (zi[a] - zi[b]);   // (Z[k] + conj Z[h-k]) / 2
    const or_ = 0.5 * (zi[a] + zi[b]), oi = -0.5 * (zr[a] - zr[b]); // (Z[k] - conj Z[h-k]) / 2i
    const c = p.cosN[k], s = -p.sinN[k];
    re[k] = er + (or_ * c - oi * s);
    im[k] = ei + (or_ * s + oi * c);
  }
  return { re, im };
}

// ------------------------------------------------------------------------------------------- matrices (cached)

const _CACHE = new Map();

/** [bands, n_fft/2+1] Float64Array: linear map from a band log-envelope to its value at the bin frequencies. */
export function _band_interp_matrix(bands, n_fft = N_FFT) {
  const key = `bim:${bands}:${n_fft}`;
  if (!_CACHE.has(key)) {
    const nb = (n_fft >> 1) + 1, centres = _mel_centres(bands), m = new Float64Array(bands * nb);
    for (let k = 0; k < nb; k++) {
      const { lo, a } = interpPos(k * SR / n_fft, centres);
      m[lo * nb + k] += 1.0 - a; // one-hot rows: v_lo * (1 - a) + v_hi * a
      m[(lo + 1) * nb + k] += a;
    }
    _CACHE.set(key, m);
  }
  return _CACHE.get(key);
}

/** log_amp rows [t, 513] -> minimum-phase phase [t, 513] (dspdec.minimum_phase), float64. */
export function _minimum_phase(logAmp, rows) {
  const nb = N_BINS, out = new Float64Array(rows * nb), c = new Float64Array(N_FFT);
  const zeros = new Float64Array(nb); // real input: no imaginary part
  for (let r = 0; r < rows; r++) {
    irfftInto(N_FFT, logAmp.subarray(r * nb, (r + 1) * nb), zeros, 0, 1, c, 0);
    for (let i = N_FFT / 2 + 1; i < N_FFT; i++) c[i] = 0.0;
    for (let i = 1; i < N_FFT / 2; i++) c[i] *= 2.0;
    const { im } = rfft(N_FFT, c, 0);
    out.set(im, r * nb);
  }
  return out;
}

export function _minphase_matrix(bands = HARM_BANDS) {
  const key = `mpm:${bands}`;
  if (!_CACHE.has(key)) {
    _CACHE.set(key, _minimum_phase(_band_interp_matrix(bands), bands));
  }
  return _CACHE.get(key);
}

export function _noise_interp_matrix(bands = NOISE_BANDS, n_fft = N_FFT) { return _band_interp_matrix(bands, n_fft); }

function toF32(a) { const o = new Float32Array(a.length); o.set(a); return o; } // numpy astype(float32): RNE

// ---------------------------------------------------------------------------------------------------------- synth

export class _Synth {
  constructor(w, seed) {
    this.w = w; this.seed = seed;
    this.hb = w.harm_bands; this.nb = w.noise_bands;
    this.nfft = w.noise_fft;
    this.n_nb = (this.nfft >> 1) + 1;
    this.nim = _noise_interp_matrix(this.nb, this.nfft);
    this.nim32 = toF32(this.nim);
    if (w.minphase) {
      this.him = _band_interp_matrix(this.hb);
      this.mpm = _minphase_matrix(this.hb);
      this.mpm32 = toF32(this.mpm);
      this.him32 = toF32(this.him);
    }
    this.theta32 = toF32(w.theta.data);
    this._mel_scale = (2595.0 / Math.log(10.0)) / (2595.0 * Math.log10(1.0 + (SR / 2) / 700.0)) * (this.hb - 1);
    const s = BigInt.asUintN(64, BigInt(seed));
    mul64(Number(s >> 32n), Number(s & 0xffffffffn), 0x9e3779b9, 0x7f4a7c15); // seed * 0x9E3779B97F4A7C15
    this._sk_hi = SM_HI; this._sk_lo = SM_LO;
  }

  /** h { data [t, 66], rows } -> { f0 [t], amp [t, 80], env [t, n_nb] (Float32Array), th [t, 80] }. */
  frame_params(h) {
    const t = h.rows, nh = h.data.length / Math.max(t, 1), hb = this.hb, nbd = this.nb, nnb = this.n_nb;
    const hd = h.data;
    const f0 = new Float64Array(t), amp = new Float64Array(t * N_HARM), th = new Float64Array(t * N_HARM);
    const env = new Float32Array(t * nnb);
    const bands = new Float32Array(hb), nbands = new Float32Array(nbd);
    let usePhaseMatrix = false, ph = null;
    if (this.w.minphase) {
      let bmax = -Infinity;
      for (let r = 0; r < t; r++) for (let b = 0; b < hb; b++) bmax = Math.max(bmax, fround(hd[r * nh + 2 + b]));
      usePhaseMatrix = this.w.mp_noclamp || bmax < 4.0;
      if (!usePhaseMatrix) {
        // the clamp at 4 is active: exact FFT path on min(bands @ him32, 4), float32 like Python
        const la = new Float64Array(t * N_BINS);
        for (let r = 0; r < t; r++) for (let k = 0; k < N_BINS; k++) {
          let s = 0.0;
          for (let b = 0; b < hb; b++) s += fround(hd[r * nh + 2 + b]) * this.him32[b * N_BINS + k];
          la[r * N_BINS + k] = Math.min(fround(s), 4.0);
        }
        ph = toF32(_minimum_phase(la, t));
      }
    }
    const fadeScale = 1.0 / (0.05 * SR / 2), fadeTop = 0.95 * SR / 2, binScale = N_FFT / SR;
    for (let r = 0; r < t; r++) {
      const o = r * nh;
      const fr = F0_REF * Math.exp(F0_SCALE * hd[o]);
      f0[r] = fr;
      const voiced = fround(1.0 / (1.0 + Math.exp(-hd[o + 1])));
      for (let b = 0; b < hb; b++) bands[b] = hd[o + 2 + b];
      for (let b = 0; b < nbd; b++) nbands[b] = hd[o + 2 + hb + b];
      // noise envelope: exp(min(nbands @ nim32, 4)) in float32
      for (let k = 0; k < nnb; k++) {
        let s = 0.0;
        for (let b = 0; b < nbd; b++) s += nbands[b] * this.nim32[b * nnb + k];
        env[r * nnb + k] = Math.exp(Math.min(fround(s), 4.0));
      }
      for (let k = 0; k < N_HARM; k++) {
        const kf = fr * (k + 1);
        const pos = fround(Math.min(Math.max(Math.log1p(kf * (1.0 / 700.0)) * this._mel_scale, 0.0), hb - 1));
        const lo = Math.min(Math.trunc(pos), hb - 2);
        const a = pos - lo;
        const vlo = bands[lo];
        const la = vlo + fround(bands[lo + 1] - vlo) * a;
        const fade = fround(Math.min(Math.max((fadeTop - kf) * fadeScale, 0.0), 1.0));
        amp[r * N_HARM + k] = Math.exp(Math.min(la, 4.0)) * fround(fade * voiced);
        if (this.w.minphase) {
          const p2 = fround(Math.min(Math.max(kf * binScale, 0.0), N_BINS - 1));
          const l2 = Math.min(Math.trunc(p2), N_BINS - 2);
          const a2 = p2 - l2;
          let g, g1;
          if (usePhaseMatrix) { // ph = bands @ mpm32 (float32), needed at two bins only
            let s0 = 0.0, s1 = 0.0;
            for (let b = 0; b < hb; b++) {
              s0 += bands[b] * this.mpm32[b * N_BINS + l2];
              s1 += bands[b] * this.mpm32[b * N_BINS + l2 + 1];
            }
            g = fround(s0); g1 = fround(s1);
          } else { g = ph[r * N_BINS + l2]; g1 = ph[r * N_BINS + l2 + 1]; }
          th[r * N_HARM + k] = g + fround(g1 - g) * a2 + this.theta32[k];
        } else th[r * N_HARM + k] = this.theta32[k];
      }
    }
    return { f0, amp, env, th };
  }

  _fade(kf) { return fround(Math.min(Math.max((0.95 * SR / 2 - kf) * (1.0 / (0.05 * SR / 2)), 0.0), 1.0)); }

  /** White spectra of frames [lo, hi): { re, im } frame-major [(hi - lo), n_nb]; complex64-rounded below 4096. */
  white(lo, hi) {
    const raw = this._white(lo, hi), nnb = this.n_nb;
    const top = Math.min(hi, WHITE_CACHE_FRAMES);
    for (let f = lo; f < top; f++) {
      const o = (f - lo) * nnb;
      for (let j = 0; j < nnb; j++) { raw.re[o + j] = fround(raw.re[o + j]); raw.im[o + j] = fround(raw.im[o + j]); }
    }
    return raw;
  }

  /** Counter-based standard-normal complex spectrum: Box-Muller of two splitmix64 hashes of (seed, f, j). */
  _white(lo, hi) {
    const nnb = this.n_nb, n = Math.max(0, hi - lo);
    const re = new Float64Array(n * nnb), im = new Float64Array(n * nnb);
    const S = 1.0 / 9007199254740992.0, twoPi = 2.0 * Math.PI;
    for (let f = lo; f < hi; f++) {
      if (f >= 2 ** 32) throw new Error('nano_dsp: frame index beyond 2^32');
      const fh = (f >>> 12) >>> 0, fl = (f << 20) >>> 0; // f << 20 as uint64
      const kh0 = (this._sk_hi ^ fh) >>> 0, kl0 = (this._sk_lo ^ fl) >>> 0;
      const o = (f - lo) * nnb;
      for (let j = 0; j < nnb; j++) {
        const kh = kh0, kl = (kl0 ^ j) >>> 0;
        splitmix64HL(kh, kl);
        const u1 = (SM_HI >>> 11) * 4294967296 + (((SM_LO >>> 11) | (SM_HI << 21)) >>> 0);
        splitmix64HL((kh ^ 0xd1b54a32) >>> 0, (kl ^ 0xd192ed03) >>> 0);
        const u2 = (SM_HI >>> 11) * 4294967296 + (((SM_LO >>> 11) | (SM_HI << 21)) >>> 0);
        const r = Math.sqrt(-2.0 * Math.log1p(-(u1 * S)));
        const ang = twoPi * (u2 * S);
        re[o + j] = r * Math.cos(ang);
        im[o + j] = r * Math.sin(ang);
      }
    }
    return { re, im };
  }

  /** One period of each frame's harmonic waveform, TABLE points + wrap: Float32Array [t, TABLE + 3]. */
  tables(amp, th, t) {
    const W = TABLE + 3, out = new Float32Array(t * W), H = (TABLE >> 1) + 1;
    const sr = new Float64Array(H), si = new Float64Array(H), tab = new Float64Array(TABLE);
    for (let r = 0; r < t; r++) {
      sr.fill(0); si.fill(0);
      for (let k = 0; k < N_HARM; k++) {
        const A = (TABLE / 2) * amp[r * N_HARM + k];
        if (this.w.minphase) { // th is float64
          const x = th[r * N_HARM + k] - Math.PI / 2;
          sr[k + 1] = A * Math.cos(x);
          si[k + 1] = A * Math.sin(x);
        } else { // th is the float32 theta: numpy evaluates exp(1j * (th - pi / 2)) in complex64
          const x = fround(th[r * N_HARM + k] - Math.PI / 2);
          sr[k + 1] = A * fround(Math.cos(x));
          si[k + 1] = A * fround(Math.sin(x));
        }
      }
      irfftInto(TABLE, sr, si, 0, 1, tab, 0);
      const o = r * W;
      out[o] = tab[TABLE - 1];
      out.set(tab, o + 1);
      out[o + TABLE + 1] = tab[0];
      out[o + TABLE + 2] = tab[1];
    }
    return out;
  }
}

// ------------------------------------------------------------------------------------------------------------ OLA

/** Streaming iSTFT (centre padding, periodic Hann, normalised by the summed squared window), as Python _OLA. */
export class _OLA {
  constructor(n_fft = N_FFT) {
    if (n_fft % HOP) throw new Error(`n_fft ${n_fft} must be a multiple of the hop ${HOP}`);
    this.n_fft = n_fft; this.m = n_fft / HOP;
    const M = n_fft + 1; // np.hanning(n_fft + 1)[:n_fft]
    this.win = new Float64Array(n_fft);
    for (let i = 0; i < n_fft; i++) this.win[i] = 0.5 + 0.5 * Math.cos(Math.PI * (1 - M + 2 * i) / (M - 1));
    this.wsq = new Float64Array(n_fft);
    for (let i = 0; i < n_fft; i++) this.wsq[i] = this.win[i] * this.win[i];
    this.out = new Float64Array(0); // blocks [base, base + len) of the padded signal, flattened
    this.norm = new Float64Array(0);
    this.base = 0; this.added = 0; this.emitted = n_fft / 2; this.total = null;
    this._td = new Float64Array(n_fft);
  }

  set_total(frames) { this.total = frames; }

  /** spec { re, im } frame-major [count, n_fft/2 + 1] -> newly final samples (Float64Array). */
  push(spec, count) {
    const n = this.n_fft, m = this.m, nb = (n >> 1) + 1;
    const need = this.added + count + m - 1 - this.base;
    if (need * HOP > this.out.length) {
      const o2 = new Float64Array(need * HOP), n2 = new Float64Array(need * HOP);
      o2.set(this.out); n2.set(this.norm);
      this.out = o2; this.norm = n2;
    }
    const td = new Float64Array(count * n);
    for (let c = 0; c < count; c++) {
      irfftInto(n, spec.re, spec.im, c * nb, 1, td, c * n);
      for (let i = 0; i < n; i++) td[c * n + i] *= this.win[i];
    }
    const j0 = this.added - this.base;
    for (let q = 0; q < m; q++) {
      for (let c = 0; c < count; c++) {
        const ob = (j0 + q + c) * HOP, src = c * n + q * HOP, ws = q * HOP;
        for (let i = 0; i < HOP; i++) { this.out[ob + i] += td[src + i]; this.norm[ob + i] += this.wsq[ws + i]; }
      }
    }
    this.added += count;
    const pad = n >> 1;
    let hi;
    if (this.total !== null && this.added === this.total) hi = (this.total - 1) * HOP + n - pad;
    else hi = this.added * HOP;
    const lo = this.emitted;
    if (hi <= lo) return new Float64Array(0);
    const b0 = this.base * HOP;
    const o = this.out.slice(lo - b0, hi - b0);
    for (let i = 0; i < o.length; i++) {
      const nm = this.norm[lo - b0 + i];
      if (nm > 1e-11) o[i] /= nm;
    }
    this.emitted = hi;
    const keep = Math.floor(hi / HOP), drop = keep - this.base;
    if (drop > 0) {
      this.out = this.out.slice(drop * HOP);
      this.norm = this.norm.slice(drop * HOP);
      this.base = keep;
    }
    return o;
  }
}

// ------------------------------------------------------------------------------------------- harmonic synthesis

/** tab [t, TABLE + 3] Float32Array; per-sample frame lo/hi, crossfade a, wrapped phase -> harmonic samples. */
export function _harm_from_tables(tab, lo, hi, a, phase) {
  const W = TABLE + 3, n = phase.length, out = new Float64Array(n), sc = TABLE / (2.0 * Math.PI);
  for (let s = 0; s < n; s++) {
    const x = phase[s] * sc;
    const i = Math.min(Math.trunc(x), TABLE - 1);
    const f = fround(x - i), as = fround(a[s]);
    if (TABLE_LINEAR) {
      const tl = lo[s] * W + i + 1, th = hi[s] * W + i + 1;
      const vl = fround(tab[tl] + fround(fround(tab[tl + 1] - tab[tl]) * f));
      const vh = fround(tab[th] + fround(fround(tab[th + 1] - tab[th]) * f));
      out[s] = fround(vl + fround(fround(vh - vl) * as));
      continue;
    }
    const cl = cubic32(tab, lo[s] * W + i, f), ch = cubic32(tab, hi[s] * W + i, f);
    out[s] = fround(cl + fround(fround(ch - cl) * as));
  }
  return out;
}

function cubic32(tab, o, f) { // Catmull-Rom, every operation rounded to float32 like the numpy float32 arrays
  const p0 = tab[o], p1 = tab[o + 1], p2 = tab[o + 2], p3 = tab[o + 3];
  const i3 = fround(fround(fround(3.0 * fround(p1 - p2)) + p3) - p0);
  const i2 = fround(fround(fround(fround(fround(2.0 * p0) - fround(5.0 * p1)) + fround(4.0 * p2)) - p3) + fround(f * i3));
  const i1 = fround(fround(p2 - p0) + fround(f * i2));
  return fround(p1 + fround(fround(0.5 * f) * i1));
}

/** Per-sample interpolation indices for samples [n0, n1) over t frames (shared by render and DspStream). */
function sampleGrid(n0, n1, t) {
  const n = n1 - n0, lo = new Int32Array(n), hi = new Int32Array(n), a = new Float64Array(n);
  for (let s = 0; s < n; s++) {
    const pos = (n0 + s) / HOP;
    const l = Math.min(Math.floor(pos), t - 1);
    lo[s] = l; hi[s] = Math.min(l + 1, t - 1);
    a[s] = Math.min(Math.max(pos - l, 0.0), 1.0);
  }
  return { lo, hi, a };
}

/** Whole-utterance render: mel channel-major [100, T] -> Float32Array of (T - 1) * 256 samples. */
export function render(w, mel, seed = 7) {
  const t = mel.length / N_MEL;
  if (!Number.isInteger(t) || t < 2) throw new Error('nano_dsp.render: need a [100, T] mel with T >= 2');
  return render_controls(w, controls(w, mel, true, true), seed);
}

/** Controls as { data, rows } (frame-major [rows, n_ctl]); a bare Float32/Float64Array is taken as [length / n_ctl, n_ctl]. */
function asControls(h, nCtl, what) {
  const c = h && h.data !== undefined ? h : { data: h, rows: h && h.length / nCtl };
  if (!(c.data instanceof Float64Array || c.data instanceof Float32Array)) {
    throw new Error(`${what}: controls must be a Float64Array or Float32Array (or { data, rows } of one)`);
  }
  if (!Number.isInteger(c.rows) || c.rows < 0 || c.data.length !== c.rows * nCtl) {
    throw new Error(`${what}: need controls [rows, ${nCtl}], got ${c.data.length} values for ${c.rows} rows`);
  }
  return c;
}

/**
 * Head outputs (controls) [T, 66] -> Float32Array of (T - 1) * 256 samples (Python render_controls). `w` needs only
 * the synth fields of a DspWeights (theta { data }, minphase, mp_noclamp, harm_bands, noise_bands, noise_fft): the
 * tiny voices (tiny_voice.js) predict the controls themselves. h: { data, rows } or a flat frame-major array.
 */
export function render_controls(w, h, seed = 7) {
  h = asControls(h, 2 + w.harm_bands + w.noise_bands, 'nano_dsp.render_controls');
  const t = h.rows;
  if (t < 2) throw new Error(`nano_dsp.render_controls: need at least 2 frames of controls, got ${t}`);
  const syn = new _Synth(w, seed);
  const { f0, amp, env, th } = syn.frame_params(h);
  const n = (t - 1) * HOP;
  const { lo, hi, a } = sampleGrid(0, n, t);
  const phase = new Float64Array(n);
  let cum = 0.0;
  for (let s = 0; s < n; s++) {
    const f0s = f0[lo[s]] * (1 - a[s]) + f0[hi[s]] * a[s];
    cum += 2.0 * Math.PI * f0s / SR;
    phase[s] = cum % (2.0 * Math.PI);
  }
  const harm = _harm_from_tables(syn.tables(amp, th, t), lo, hi, a, phase);
  const ola = new _OLA(w.noise_fft);
  ola.set_total(t);
  const noise = ola.push(noiseSpec(env, syn.white(0, t), t, syn.n_nb), t);
  const out = new Float32Array(n);
  for (let s = 0; s < n; s++) out[s] = harm[s] + noise[s];
  return out;
}

function noiseSpec(env, white, t, nnb) { // env (float32) * white (complex128)
  const re = new Float64Array(t * nnb), im = new Float64Array(t * nnb);
  for (let i = 0; i < t * nnb; i++) { re[i] = env[i] * white.re[i]; im[i] = env[i] * white.im[i]; }
  return { re, im };
}

function concatF64(a, b) {
  if (!a.length) return b;
  if (!b.length) return a;
  const o = new Float64Array(a.length + b.length);
  o.set(a); o.set(b, a.length);
  return o;
}

/** Incremental render. push(mel_frames channel-major [100, k], final) -> newly final samples (Float32Array). */
export class DspStream {
  constructor(w, seed = 7) {
    this.w = w; this.syn = new _Synth(w, seed);
    this.mel = new Float64Array(64 * N_MEL); // frame-major [frames, 100], grown by doubling
    this.mel_frames = 0;
    this.final = false;
    this.ctl_rows = 0;                      // controls computed for frames [0, ctl_rows)
    this.f0 = new Float64Array(0);          // views of the first ctl_rows rows of growable buffers
    this.tab = new Float32Array(0);
    this._f0Buf = new Float64Array(64);
    this._tabBuf = new Float32Array(64 * (TABLE + 3));
    this.istft = new _OLA(w.noise_fft);
    this.noise_buf = new Float64Array(0);
    this.harm_done = 0; this.out_done = 0;
    this.phase = 0.0;                       // running phase (float64) after harm_done samples
    this.harm_buf = new Float64Array(0);
  }

  _compute_controls() {
    const tHave = this.mel_frames, done = this.ctl_rows, w = this.w;
    const end = this.final ? tHave : tHave - w.lookahead;
    if (end <= done) return;
    const lo = Math.max(0, done - w.left_halo);
    const hi = this.final ? tHave : end + w.lookahead;
    const hAll = controlsFrameMajor(w, this.mel.subarray(lo * N_MEL, hi * N_MEL), hi - lo, lo === 0, this.final);
    const first = lo === 0 ? 0 : lo + w.left_halo;
    const nh = 2 + w.harm_bands + w.noise_bands;
    const h = { data: hAll.data.subarray((done - first) * nh, (end - first) * nh), rows: end - done };
    this.ctl_rows += h.rows;
    const { f0, amp, env, th } = this.syn.frame_params(h);
    const t0 = this.f0.length, t1 = t0 + h.rows, W = TABLE + 3;
    if (t1 > this._f0Buf.length) { // grow by doubling (Python concatenates; same contents)
      const cap = Math.max(t1, 2 * this._f0Buf.length);
      const nf = new Float64Array(cap); nf.set(this._f0Buf.subarray(0, t0)); this._f0Buf = nf;
      const nt = new Float32Array(cap * W); nt.set(this._tabBuf.subarray(0, t0 * W)); this._tabBuf = nt;
    }
    this._f0Buf.set(f0, t0);
    this._tabBuf.set(this.syn.tables(amp, th, h.rows), t0 * W);
    this.f0 = this._f0Buf.subarray(0, t1);
    this.tab = this._tabBuf.subarray(0, t1 * W);
    if (this.final) this.istft.set_total(end);
    const spec = noiseSpec(env, this.syn.white(done, end), h.rows, this.syn.n_nb);
    this.noise_buf = concatF64(this.noise_buf, this.istft.push(spec, h.rows));
  }

  _harmonic() {
    const t = this.f0.length;
    const total = this.final ? (this.mel_frames - 1) * HOP : null;
    const ready = !this.final || t < this.mel_frames ? (t - 1) * HOP : total;
    if (ready === null || ready <= this.harm_done) return;
    const { lo, hi, a } = sampleGrid(this.harm_done, ready, t);
    const n = ready - this.harm_done, phase = new Float64Array(n);
    let s = 0.0, cum = 0.0;
    for (let i = 0; i < n; i++) {
      s += 2.0 * Math.PI * (this.f0[lo[i]] * (1 - a[i]) + this.f0[hi[i]] * a[i]) / SR;
      cum = this.phase + s;
      phase[i] = cum % (2.0 * Math.PI);
    }
    this.phase = cum;
    this.harm_buf = concatF64(this.harm_buf, _harm_from_tables(this.tab, lo, hi, a, phase));
    this.harm_done = ready;
  }

  push(melFrames, final = false) {
    if (this.final) throw new Error('push after final');
    const k = melFrames.length / N_MEL;
    if (!Number.isInteger(k)) throw new Error('nano_dsp.DspStream.push: mel length is not a multiple of 100');
    if ((this.mel_frames + k) * N_MEL > this.mel.length) {
      const g = new Float64Array(Math.max(this.mel.length * 2, (this.mel_frames + k) * N_MEL));
      g.set(this.mel.subarray(0, this.mel_frames * N_MEL)); this.mel = g;
    }
    for (let c = 0; c < N_MEL; c++) for (let i = 0; i < k; i++) this.mel[(this.mel_frames + i) * N_MEL + c] = melFrames[c * k + i];
    this.mel_frames += k;
    this.final = final;
    this._compute_controls();
    this._harmonic();
    let n = Math.min(this.harm_buf.length, this.noise_buf.length);
    if (final) n = Math.min(n, (this.mel_frames - 1) * HOP - this.out_done);
    n = Math.max(n, 0);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = this.harm_buf[i] + this.noise_buf[i];
    this.harm_buf = this.harm_buf.slice(n); this.noise_buf = this.noise_buf.slice(n);
    this.out_done += n;
    return out;
  }
}

/**
 * Incremental synth from controls (Python ControlStream): push(h, final) -> newly final samples (Float32Array).
 * h is { data, rows } or a flat frame-major [k, 66] array, k >= 1. The pieces concatenate to render_controls() of all
 * pushed controls to float rounding: the noise is per-frame counter-based and the harmonic phase is carried in float64.
 */
export class ControlStream {
  constructor(w, seed = 7) {
    this.syn = new _Synth(w, seed);
    this.n_ctl = 2 + w.harm_bands + w.noise_bands;
    this.frames = 0;
    this.final = false;
    this.f0 = new Float64Array(0);          // views of the first `frames` rows of growable buffers
    this.tab = new Float32Array(0);
    this._f0Buf = new Float64Array(64);
    this._tabBuf = new Float32Array(64 * (TABLE + 3));
    this.istft = new _OLA(w.noise_fft);
    this.noise_buf = new Float64Array(0);
    this.harm_buf = new Float64Array(0);
    this.harm_done = 0; this.out_done = 0;
    this.phase = 0.0;                       // running phase (float64) after harm_done samples
  }

  push(h, final = false) {
    if (this.final) throw new Error('push after final');
    h = asControls(h, this.n_ctl, 'nano_dsp.ControlStream.push');
    if (h.rows === 0) throw new Error('nano_dsp.ControlStream.push: empty chunk');
    const done = this.frames;
    if (final && done + h.rows < 2) throw new Error('nano_dsp.ControlStream: need at least 2 frames in total');
    this.frames += h.rows;
    this.final = final;
    const { f0, amp, env, th } = this.syn.frame_params(h);
    const t = this.frames, W = TABLE + 3;
    if (t > this._f0Buf.length) { // grow by doubling (Python concatenates; same contents)
      const cap = Math.max(t, 2 * this._f0Buf.length);
      const nf = new Float64Array(cap); nf.set(this._f0Buf.subarray(0, done)); this._f0Buf = nf;
      const nt = new Float32Array(cap * W); nt.set(this._tabBuf.subarray(0, done * W)); this._tabBuf = nt;
    }
    this._f0Buf.set(f0, done);
    this._tabBuf.set(this.syn.tables(amp, th, h.rows), done * W);
    this.f0 = this._f0Buf.subarray(0, t);
    this.tab = this._tabBuf.subarray(0, t * W);
    if (final) this.istft.set_total(t);
    const spec = noiseSpec(env, this.syn.white(done, t), h.rows, this.syn.n_nb);
    this.noise_buf = concatF64(this.noise_buf, this.istft.push(spec, h.rows));
    const ready = (t - 1) * HOP;
    if (ready > this.harm_done) {
      const { lo, hi, a } = sampleGrid(this.harm_done, ready, t);
      const n = ready - this.harm_done, phase = new Float64Array(n);
      let s = 0.0, cum = 0.0;
      for (let i = 0; i < n; i++) { // self.phase + np.cumsum(...): the running sum first, then the offset
        s += 2.0 * Math.PI * (this.f0[lo[i]] * (1 - a[i]) + this.f0[hi[i]] * a[i]) / SR;
        cum = this.phase + s;
        phase[i] = cum % (2.0 * Math.PI);
      }
      this.phase = cum;
      this.harm_buf = concatF64(this.harm_buf, _harm_from_tables(this.tab, lo, hi, a, phase));
      this.harm_done = ready;
    }
    let k = Math.min(this.harm_buf.length, this.noise_buf.length);
    if (final) k = Math.min(k, (t - 1) * HOP - this.out_done);
    k = Math.max(k, 0);
    const out = new Float32Array(k);
    for (let i = 0; i < k; i++) out[i] = this.harm_buf[i] + this.noise_buf[i];
    this.harm_buf = this.harm_buf.slice(k); this.noise_buf = this.noise_buf.slice(k);
    this.out_done += k;
    return out;
  }
}

/**
 * nano_dsp.stream_local with prefix_ids null: durations and the token stage over the whole id sequence, then the
 * frame stage and the decoder chunk by chunk (first `first_chunk_frames` + the decoder look-ahead, doubling up
 * to `chunk_frames`). Yields Float32Array pieces; concatenated they equal render() to float32 rounding.
 * front_w: nano_front.NanoWeights; dspw: DspWeights; full_ids: array of ids or a function returning one.
 */
export function* stream_local(front_w, dspw, prefix_ids, full_ids, { seed = 7, length_scale = 1.0,
  first_chunk_frames = 4, chunk_frames = 128 } = {}) {
  if (prefix_ids !== null && prefix_ids !== undefined) {
    throw new Error('nano_dsp.stream_local: the prefix (first-words) path is not ported; pass prefix_ids = null');
  }
  if (first_chunk_frames < 1 || chunk_frames < first_chunk_frames) {
    throw new Error(`need 1 <= first_chunk_frames <= chunk_frames, got ${first_chunk_frames}, ${chunk_frames}`);
  }
  const acHalo = acoustic_halo_frames(front_w.m);
  const ds = new DspStream(dspw, seed);
  let pushed = 0, size = first_chunk_frames + dspw.lookahead;
  const ids = Array.from(typeof full_ids === 'function' ? full_ids() : full_ids, Number);
  if (!ids.length) throw new Error('nano: empty phoneme id sequence');
  const durations = duration_forward(front_w, ids, length_scale);
  const plan = acoustic_plan(front_w, ids, durations);
  const total = plan.frames;
  if (total < 2) throw new Error('nano_dsp: need at least 2 frames');
  while (pushed < total) {
    const b = Math.min(total, pushed + size);
    const alo = Math.max(0, pushed - acHalo), ahi = Math.min(total, b + acHalo);
    const win = acoustic_frames(front_w, plan, alo, ahi), wt = ahi - alo, k = b - pushed;
    const chunk = new Float32Array(N_MEL * k);
    for (let c = 0; c < N_MEL; c++) chunk.set(win.subarray(c * wt + pushed - alo, c * wt + b - alo), c * k);
    const out = ds.push(chunk, b === total);
    if (out.length) yield out;
    pushed = b;
    size = Math.min(chunk_frames, size * 2);
  }
}
