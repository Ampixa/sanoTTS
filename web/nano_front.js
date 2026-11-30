/*
 * Duration + acoustic front end of the nano voices (int8 front_q8.bin -> mel-100), browser / Node.
 *
 * One-to-one JavaScript port of the folded-weight inference path of pypkg/sanotts/nano.py: NanoWeights (the
 * int8 / float32 row reader driven by nano_q8_meta.h), _front_plan, _residual_stack (_conv_k, _silu_tanh),
 * duration_forward, acoustic_plan, acoustic_frames, acoustic_halo_frames, is_local. The Python code runs in
 * float32 (numpy); every elementwise step here is rounded with Math.fround in the same order, and each matmul
 * accumulates in float64 and rounds once (numpy's sgemm accumulates in float32 in an unspecified order, so the
 * two agree to float32 rounding, not bit for bit).
 *
 * Layout: activations are channel-major [C, T] Float32Arrays, as the Python [C, T] arrays; acoustic_frames
 * returns mel [100, hi - lo] channel-major, the layout nano_dsp.js DspStream.push takes.
 *
 * ES module, no dependencies.
 */

const fround = Math.fround;

/** `#define NAME value` lines of nano_q8_meta.h -> { NAME: int }. */
export function parse_meta_header(text) {
  const out = {};
  const re = /^#define\s+([A-Z0-9_]+)\s+(-?\d+)\s*$/;
  for (const line of String(text).split(/\r?\n/)) {
    const m = re.exec(line.trim());
    if (m) out[m[1]] = Number(m[2]);
  }
  if (!('NANO_FRONT_BYTES' in out)) throw new Error('nano_front: this does not look like a nano meta header');
  return out;
}

export function is_local(meta) { return (meta.NANO_LOCAL_FEATURES || 0) === 1; }

/** Frames of context each side that make acoustic_frames exact. */
export function acoustic_halo_frames(meta) { return meta.NANO_AC_DEPTH * 2 * Math.floor(meta.NANO_AC_KERNEL / 2); }

export function duration_halo_tokens(meta) { return meta.NANO_DUR_DEPTH * 2 * Math.floor(meta.NANO_DUR_KERNEL / 2); }

export function token_halo_tokens(meta) { return meta.NANO_AC_TOKEN_DEPTH * 2 * Math.floor(meta.NANO_AC_KERNEL / 2); }

export class NanoWeights {
  /** front: Uint8Array of front_q8.bin; meta: parse_meta_header() of the voice's nano_q8_meta.h. */
  constructor(front, meta) {
    if (!(front instanceof Uint8Array)) throw new TypeError('nano_front: front must be a Uint8Array');
    if (front.length !== meta.NANO_FRONT_BYTES) {
      throw new Error(`nano_front: front blob is ${front.length} bytes, header says ${meta.NANO_FRONT_BYTES}`);
    }
    this.front = front;
    this.m = meta;
    this.dv = new DataView(front.buffer, front.byteOffset, front.byteLength);
    this._plan = null;
  }

  _need(key) {
    if (!(key in this.m)) throw new Error(`nano_front: header lacks ${key}`);
    return this.m[key];
  }

  _f32(off, count) {
    if (off + 4 * count > this.front.length) throw new Error('nano_front: f32 region past the end of the blob');
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) out[i] = this.dv.getFloat32(off + 4 * i, true);
    return out;
  }

  /** One weight region -> { weight: Float32Array [out, inFlat] (dequantised), bias: Float32Array [out] }. */
  front_q8(name, outCh, inFlat) {
    const offW = this._need(`NOFF_${name}_W8`), offS = this._need(`NOFF_${name}_SCALE`);
    const offB = this._need(`NOFF_${name}_BIAS`), n16 = this._need(`NANO_${name}_N16`);
    const weight = new Float32Array(outCh * inFlat);
    if ((this.m.NANO_WEIGHT_FORMAT || 0) === 1) {
      for (let o = 0; o < outCh; o++) for (let i = 0; i < inFlat; i++) {
        weight[o * inFlat + i] = this.dv.getFloat32(offW + 4 * (o * n16 + i), true);
      }
    } else {
      if (offW + outCh * n16 > this.front.length) throw new Error(`nano_front: ${name} rows past the end of the blob`);
      const scale = this._f32(offS, outCh);
      for (let o = 0; o < outCh; o++) for (let i = 0; i < inFlat; i++) {
        weight[o * inFlat + i] = fround(this.dv.getInt8(offW + o * n16 + i) * scale[o]); // q.astype(f32) * scale
      }
    }
    return { weight, bias: this._f32(offB, outCh) };
  }

  front_f32(name, count) { return this._f32(this._need(`NOFF_${name}_F32`), count); }
}

/** The front end's weights with constants folded (nano._front_plan), built once per NanoWeights. */
export function _front_plan(w) {
  if (w._plan) return w._plan;
  const m = w.m;
  const blocks = (prefix, depth, hidden, kernel) => {
    const out = [];
    for (let b = 0; b < depth; b++) {
      const c0 = w.front_q8(`${prefix}${b}_C0`, hidden, hidden * kernel);
      const c1 = w.front_q8(`${prefix}${b}_C1`, hidden, hidden * kernel);
      const scale = w.front_f32(`${prefix}${b}_SCALE`, 1)[0];
      const w1 = new Float32Array(c1.weight.length), b1 = new Float32Array(hidden);
      for (let i = 0; i < w1.length; i++) w1[i] = c1.weight[i] * scale; // float64 product, rounded to float32
      for (let i = 0; i < hidden; i++) b1[i] = c1.bias[i] * scale;
      out.push({ w0: c0.weight, b0: c0.bias, w1, b1 });
    }
    return out;
  };
  const v = m.NANO_VOCAB, hd = m.NANO_DUR_HIDDEN, ha = m.NANO_AC_HIDDEN, mels = m.NANO_MELS;
  const durE = w.front_f32('DUR_EMB', v * hd), acE = w.front_f32('AC_EMB', v * ha);
  const proj = w.front_q8('DUR_PROJ', hd, hd + 3), tproj = w.front_q8('AC_TPROJ', ha, ha + 2);
  const fproj = w.front_q8('AC_FPROJ', ha, ha + 3);
  const dout = w.front_q8('DUR_OUT', 1, hd), aout = w.front_q8('AC_OUT', mels, ha);
  const embTable = (pw, cols, E, H) => { // (pw[:, :H] @ E.T) in float64 -> float32, [H, v]
    const out = new Float32Array(H * v);
    for (let h = 0; h < H; h++) for (let t = 0; t < v; t++) {
      let s = 0.0;
      for (let k = 0; k < H; k++) s += pw[h * cols + k] * E[t * H + k];
      out[h * v + t] = s;
    }
    return out;
  };
  const cols = (W, nIn, from, n, H) => { // W[:, from:from+n] -> [H, n]
    const out = new Float32Array(H * n);
    for (let h = 0; h < H; h++) for (let j = 0; j < n; j++) out[h * n + j] = W[h * nIn + from + j];
    return out;
  };
  w._plan = {
    dur_emb: embTable(proj.weight, hd + 3, durE, hd),
    dur_feat: cols(proj.weight, hd + 3, hd, 3, hd),
    dur_b: proj.bias,
    dur_blocks: blocks('DUR_B', m.NANO_DUR_DEPTH, hd, m.NANO_DUR_KERNEL),
    dur_out_w: dout.weight, dur_out_b: dout.bias[0],
    tok_emb: embTable(tproj.weight, ha + 2, acE, ha),
    tok_feat: cols(tproj.weight, ha + 2, ha, 2, ha),
    tok_b: tproj.bias,
    tok_blocks: blocks('AC_TB', m.NANO_AC_TOKEN_DEPTH, ha, m.NANO_AC_KERNEL),
    fr_tok: cols(fproj.weight, ha + 3, 0, ha, ha),
    fr_feat: cols(fproj.weight, ha + 3, ha, 3, ha),
    fr_b: fproj.bias,
    fr_blocks: blocks('AC_FB', m.NANO_AC_DEPTH, ha, m.NANO_AC_KERNEL),
    out_w: aout.weight, out_b: aout.bias,
  };
  return w._plan;
}

/** conv1d for kernel > 1, 'same' zero padding: x [Cin, T], w [Cout, Cin*K] (k fastest) -> [Cout, T]. */
export function _conv_k(x, cin, t, w, b, kernel) {
  const cout = b.length, pad = kernel >> 1, out = new Float32Array(cout * t), acc = new Float64Array(t);
  for (let co = 0; co < cout; co++) {
    acc.fill(0);
    for (let ci = 0; ci < cin; ci++) {
      const xr = ci * t;
      for (let k = 0; k < kernel; k++) {
        const wv = w[(co * cin + ci) * kernel + k], sh = k - pad;
        const s0 = Math.max(0, -sh), s1 = Math.min(t, t - sh);
        for (let s = s0; s < s1; s++) acc[s] += wv * x[xr + s + sh];
      }
    }
    const o = co * t, bv = b[co];
    for (let s = 0; s < t; s++) out[o + s] = fround(acc[s]) + bv; // out = w @ gathered (f32); out += b
  }
  return out;
}

/** x * sigmoid(x) as x * (1 + tanh(x / 2)) / 2, every step rounded to float32 (nano._silu_tanh). */
export function _silu_tanh(x) {
  const h = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const xv = x[i];
    let v = fround(xv * 0.5);
    v = fround(Math.tanh(v));
    v = fround(v + 1.0);
    v = fround(v * xv);
    h[i] = v * 0.5;
  }
  return h;
}

/** residual_block over folded (w0, b0, w1 * scale, b1 * scale) layers; x [C, T]. */
export function _residual_stack(x, c, t, blocks, kernel) {
  for (const { w0, b0, w1, b1 } of blocks) {
    const h = _conv_k(_silu_tanh(_conv_k(x, c, t, w0, b0, kernel)), c, t, w1, b1, kernel);
    for (let i = 0; i < h.length; i++) h[i] = h[i] + x[i];
    x = h;
  }
  return x;
}

/** float32 np.linspace(0, 1, n) (one zero when n == 1). */
export function _unit_ramp(n) {
  const out = new Float32Array(n);
  if (n > 1) {
    const step = 1.0 / (n - 1);
    for (let i = 0; i < n - 1; i++) out[i] = i * step;
    out[n - 1] = 1.0;
  }
  return out;
}

function roundHalfEven(x) { // np.round
  const r = Math.round(x);
  return (Math.abs(x % 1) === 0.5 && r % 2 !== 0) ? r - 1 : r;
}

function checkIds(w, ids) {
  const v = w.m.NANO_VOCAB;
  if (!ids.length) throw new Error('nano: empty phoneme id sequence');
  for (const id of ids) {
    if (!Number.isInteger(id) || id < 0 || id >= v) throw new Error(`nano: phoneme id ${id} outside the vocabulary (${v})`);
  }
}

/** Phoneme ids -> Int32Array of frame counts, one per token (nano.duration_forward). */
export function duration_forward(w, ids, length_scale = 1.0) {
  checkIds(w, ids);
  const m = w.m, p = _front_plan(w), n = ids.length, H = m.NANO_DUR_HIDDEN, V = m.NANO_VOCAB;
  const x = new Float32Array(H * n);
  for (let h = 0; h < H; h++) for (let t = 0; t < n; t++) x[h * n + t] = p.dur_emb[h * V + ids[t]];
  if (is_local(m)) {
    for (let h = 0; h < H; h++) {
      const c = fround(p.dur_feat[h * 3 + 2] + p.dur_b[h]);
      for (let t = 0; t < n; t++) x[h * n + t] = x[h * n + t] + c;
    }
  } else {
    const ramp = _unit_ramp(n);
    const lh = fround(Math.log1p(Math.max(n, 1)) / Math.log1p(m.NANO_DUR_MAX_TOKENS));
    for (let h = 0; h < H; h++) {
      const c = fround(fround(fround(p.dur_feat[h * 3 + 1] * lh) + p.dur_feat[h * 3 + 2]) + p.dur_b[h]);
      for (let t = 0; t < n; t++) {
        x[h * n + t] = x[h * n + t] + fround(p.dur_feat[h * 3] * ramp[t]);
        x[h * n + t] = x[h * n + t] + c;
      }
    }
  }
  const y = _residual_stack(x, H, n, p.dur_blocks, m.NANO_DUR_KERNEL);
  const out = new Int32Array(n), maxD = m.NANO_DUR_MAX_DURATION;
  for (let t = 0; t < n; t++) {
    let s = 0.0;
    for (let h = 0; h < H; h++) s += p.dur_out_w[h] * y[h * n + t];
    const logd = fround(fround(s) + p.dur_out_b);
    const d = roundHalfEven(fround(Math.max(fround(Math.exp(logd)), 1.0) * length_scale));
    out[t] = Math.min(Math.max(d, 1), maxD);
  }
  return out;
}

/** Token stage + frame features (nano.acoustic_plan): { token_x, frame_token, frame_feats [3, T], token_f, frames }. */
export function acoustic_plan(w, ids, durations) {
  checkIds(w, ids);
  if (durations.length !== ids.length) throw new Error('nano: one duration per token is required');
  const m = w.m, p = _front_plan(w), n = ids.length, H = m.NANO_AC_HIDDEN, V = m.NANO_VOCAB;
  const local = is_local(m);
  let maxDur = m.NANO_DUR_MAX_DURATION;
  if (!local) { maxDur = 1.0; for (const d of durations) maxDur = Math.max(maxDur, fround(d)); }
  const lmax = Math.log1p(maxDur);
  const hint = new Float32Array(n);
  for (let t = 0; t < n; t++) hint[t] = fround(Math.log1p(fround(durations[t]))) / lmax;
  const x = new Float32Array(H * n), ramp = local ? null : _unit_ramp(n);
  for (let h = 0; h < H; h++) for (let t = 0; t < n; t++) {
    let v = p.tok_emb[h * V + ids[t]];
    if (!local) v = fround(v + fround(p.tok_feat[h * 2] * ramp[t]));
    v = fround(v + fround(p.tok_feat[h * 2 + 1] * hint[t]));
    x[h * n + t] = v + p.tok_b[h];
  }
  const token_x = _residual_stack(x, H, n, p.tok_blocks, m.NANO_AC_KERNEL);
  let frames = 0;
  for (const d of durations) {
    if (!Number.isInteger(d) || d < 0) throw new Error(`nano: bad duration ${d}`);
    frames += d;
  }
  const frame_token = new Int32Array(frames), feats = new Float32Array(3 * frames);
  const fr = local ? null : _unit_ramp(frames), tokenCount = fround(Math.max(n - 1, 1));
  let f = 0;
  for (let t = 0; t < n; t++) {
    const d = durations[t], span = fround(d - 1);
    for (let j = 0; j < d; j++, f++) {
      frame_token[f] = t;
      if (!local) { feats[f] = fr[f]; feats[frames + f] = fround(t) / tokenCount; }
      feats[2 * frames + f] = span > 0 ? fround(j) / span : 0.0;
    }
  }
  const token_f = new Float32Array(H * n);
  for (let h = 0; h < H; h++) for (let t = 0; t < n; t++) {
    let s = 0.0;
    for (let k = 0; k < H; k++) s += p.fr_tok[h * H + k] * token_x[k * n + t];
    token_f[h * n + t] = fround(s) + p.fr_b[h];
  }
  return { token_x, n_tokens: n, frame_token, frame_feats: feats, token_f, frames };
}

/** The frame stage over frames [lo, hi) only -> mel Float32Array [100, hi - lo] (nano.acoustic_frames). */
export function acoustic_frames(w, plan, lo, hi) {
  if (!(0 <= lo && lo <= hi && hi <= plan.frames)) throw new Error(`nano: frame range [${lo}, ${hi}) is invalid`);
  const m = w.m, p = _front_plan(w), H = m.NANO_AC_HIDDEN, n = plan.n_tokens, t = hi - lo, T = plan.frames;
  const x = new Float32Array(H * t), ff = plan.frame_feats;
  for (let h = 0; h < H; h++) for (let s = 0; s < t; s++) {
    const f = lo + s;
    const proj = p.fr_feat[h * 3] * ff[f] + p.fr_feat[h * 3 + 1] * ff[T + f] + p.fr_feat[h * 3 + 2] * ff[2 * T + f];
    x[h * t + s] = plan.token_f[h * n + plan.frame_token[f]] + fround(proj);
  }
  const y = _residual_stack(x, H, t, p.fr_blocks, m.NANO_AC_KERNEL);
  const mels = m.NANO_MELS, out = new Float32Array(mels * t), acc = new Float64Array(t);
  for (let c = 0; c < mels; c++) {
    acc.fill(0);
    for (let h = 0; h < H; h++) {
      const wv = p.out_w[c * H + h], yr = h * t;
      for (let s = 0; s < t; s++) acc[s] += wv * y[yr + s];
    }
    for (let s = 0; s < t; s++) out[c * t + s] = fround(acc[s]) + p.out_b[c];
  }
  return out;
}
