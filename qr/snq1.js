/**
 * SNQ1 Decoder (ES module, zero dependencies)
 * Decodes Base43 QR fragment -> SNQ1 binary -> exact standard SNT1 float16 blob (bit-identical to Python snq1.py).
 */

export const SNQ1_MAGIC = "SNQ1";
export const ALPH43 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ$*+-./:";
const ALPH43_MAP = new Int16Array(128).fill(-1);
for (let i = 0; i < ALPH43.length; i++) ALPH43_MAP[ALPH43.charCodeAt(i)] = i;

const RANS_L = 0x10000;

export function base43Decode(str) {
  const s = str.trim().toUpperCase();
  const n = s.length;
  const out = new Uint8Array(Math.floor(n / 3) * 2 + (n % 3 === 2 ? 1 : 0));
  let i = 0, o = 0;
  while (i + 2 < n) {
    const a = ALPH43_MAP[s.charCodeAt(i)], b = ALPH43_MAP[s.charCodeAt(i + 1)], c = ALPH43_MAP[s.charCodeAt(i + 2)];
    if (a < 0 || b < 0 || c < 0) throw new Error(`Invalid Base43 char at index ${i}`);
    const v = a + 43 * b + 1849 * c;
    if (v > 0xFFFF) throw new Error(`Base43 overflow at index ${i}`);
    out[o++] = (v >>> 8) & 0xFF;
    out[o++] = v & 0xFF;
    i += 3;
  }
  if (i + 1 < n) {
    const a = ALPH43_MAP[s.charCodeAt(i)], b = ALPH43_MAP[s.charCodeAt(i + 1)];
    if (a < 0 || b < 0) throw new Error(`Invalid Base43 char at index ${i}`);
    const v = a + 43 * b;
    if (v > 0xFF) throw new Error(`Base43 tail overflow at index ${i}`);
    out[o++] = v & 0xFF;
  } else if (i < n) {
    throw new Error("Truncated Base43 string");
  }
  return out;
}

export function halfToFloat(h) {
  const s = (h & 0x8000) ? -1 : 1;
  const e = (h >>> 10) & 0x1F;
  const f = h & 0x3FF;
  if (e === 0) return s * f * 5.960464477539063e-8; // 2^-24
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * Math.pow(2, e - 15);
}

const _f64 = new Float64Array(1);
const _u32 = new Uint32Array(_f64.buffer);
/** Exact IEEE-754 binary64 -> binary16 (round half to even, zero double-rounding, matches numpy float16 bit-for-bit). */
export function floatToHalf(val) {
  _f64[0] = val;
  const lo = _u32[0], hi = _u32[1];
  const sign = (hi >>> 16) & 0x8000;
  const exp64 = (hi >>> 20) & 0x7FF;
  const fracHi = hi & 0xFFFFF;
  if (exp64 === 0x7FF) return sign | 0x7C00 | ((fracHi || lo) ? 0x200 : 0);
  if (exp64 === 0) return sign;
  const exp16 = exp64 - 1023 + 15;
  if (exp16 >= 31) return sign | 0x7C00;
  if (exp16 <= 0) {
    if (exp16 < -10) return sign;
    const shift = 11 - exp16; // 11..21 bits to drop from 21-bit (1|fracHi)
    const sig = 0x100000 | fracHi;
    const mant = sig >>> shift;
    const remHi = sig & ((1 << shift) - 1);
    const half = 1 << (shift - 1);
    const roundUp = (remHi > half) || (remHi === half && (lo !== 0 || (mant & 1) !== 0));
    return sign | (mant + (roundUp ? 1 : 0));
  }
  const mant = fracHi >>> 10;
  const remHi = fracHi & 0x3FF;
  const roundUp = (remHi > 0x200) || (remHi === 0x200 && (lo !== 0 || (mant & 1) !== 0));
  return sign | (((exp16 << 10) | mant) + (roundUp ? 1 : 0));
}

function tensorPlan(nTok, nFrm) {
  const plan = [
    ["emb.weight", 2, false],
    ["proj.weight", 2, false],
    ["proj.bias", 4, false],
  ];
  for (let i = 0; i < nTok; i++) {
    plan.push(
      [`tok.${i}.dw.weight`, 2, false],
      [`tok.${i}.dw.bias`, 4, false],
      [`tok.${i}.n.weight`, 4, true],
      [`tok.${i}.n.bias`, 4, false],
      [`tok.${i}.p1.weight`, 0, false],
      [`tok.${i}.p1.bias`, 4, false],
      [`tok.${i}.p2.weight`, 0, false],
      [`tok.${i}.p2.bias`, 4, false],
      [`tok.${i}.gamma`, 4, false],
    );
  }
  plan.push(["dur.weight", 4, false], ["pos.weight", 2, false], ["pos.bias", 4, false]);
  for (let i = 0; i < nFrm; i++) {
    plan.push(
      [`frm.${i}.dw.weight`, 2, false],
      [`frm.${i}.dw.bias`, 4, false],
      [`frm.${i}.n.weight`, 4, true],
      [`frm.${i}.n.bias`, 4, false],
      [`frm.${i}.p1.weight`, 1, false],
      [`frm.${i}.p1.bias`, 4, false],
      [`frm.${i}.p2.weight`, 1, false],
      [`frm.${i}.p2.bias`, 4, false],
      [`frm.${i}.gamma`, 4, false],
    );
  }
  plan.push(
    ["head.weight:0:1", 3, false],
    ["head.weight:1:2", 3, false],
    ["head.weight:2:42", 3, false],
    ["head.weight:42:66", 3, false],
  );
  return plan;
}

function ransDecode(data, offset, groupSpecs) {
  let pos = offset;
  const end = data.length;
  if (end - pos < 4) throw new Error("SNQ1 rANS stream truncated");
  let state = (((data[pos] << 24) | (data[pos + 1] << 16) | (data[pos + 2] << 8) | data[pos + 3]) >>> 0);
  pos += 4;
  const out = [];
  for (const [count, freqs] of groupSpecs) {
    const cum = new Int32Array(freqs.length);
    let acc = 0;
    const lut = new Uint8Array(256);
    for (let s = 0; s < freqs.length; s++) {
      cum[s] = acc;
      const f = freqs[s];
      for (let k = 0; k < f; k++) lut[acc + k] = s;
      acc += f;
    }
    if (acc !== 256) throw new Error(`Bad rANS frequency sum ${acc}`);
    const arr = new Uint8Array(count);
    for (let i = 0; i < count; i++) {
      const slot = state & 0xFF;
      const sym = lut[slot];
      arr[i] = sym;
      state = (freqs[sym] * (state >>> 8) + (slot - cum[sym])) >>> 0;
      while (state < RANS_L && pos < end) {
        state = (((state << 8) | data[pos++]) >>> 0);
      }
    }
    out.push(arr);
  }
  return out;
}

/**
 * Decode SNQ1 Uint8Array -> { snt1: Uint8Array, info: object, layers: array }.
 */
export function unpackSnq1ToSnt1(u8) {
  if (!(u8 instanceof Uint8Array)) u8 = new Uint8Array(u8);
  const magic = String.fromCharCode(u8[0], u8[1], u8[2], u8[3]);
  if (magic !== SNQ1_MAGIC) throw new Error(`Expected SNQ1 magic, got ${JSON.stringify(magic)}`);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let pos = 4;
  const ver = u8[pos++], flags = u8[pos++];
  if (ver !== 1) throw new Error(`Unsupported SNQ1 version ${ver}`);
  const V = u8[pos++], e = u8[pos++], d = u8[pos++], nTok = u8[pos++], nFrm = u8[pos++];
  const kern = u8[pos++], mult = u8[pos++], nOut = u8[pos++], hb = u8[pos++], nb = u8[pos++];
  const thetaBits = u8[pos++];
  const nfft = dv.getUint16(pos, true); pos += 2;
  const maxQ = [u8[pos++], u8[pos++], u8[pos++], u8[pos++], u8[pos++]];

  const maskLen = (V + 7) >> 3;
  const activeIds = [];
  for (let i = 0; i < V; i++) {
    if ((u8[pos + (i >> 3)] >> (i & 7)) & 1) activeIds.push(i);
  }
  pos += maskLen;

  // Unpack theta
  const tNbytes = (80 * thetaBits + 7) >> 3;
  const lv = 1 << thetaBits, tmask = lv - 1;
  let bitbuf = 0, nbits = 0, bi = pos;
  const theta = new Float32Array(80);
  for (let i = 0; i < 80; i++) {
    while (nbits < thetaBits) { bitbuf |= u8[bi++] << nbits; nbits += 8; }
    const q = bitbuf & tmask;
    bitbuf >>>= thetaBits; nbits -= thetaBits;
    theta[i] = -Math.PI + ((q + 0.5) / lv) * (2.0 * Math.PI);
  }
  pos += tNbytes;

  const durB = halfToFloat(dv.getUint16(pos, true)); pos += 2;
  const hlo = halfToFloat(dv.getUint16(pos, true)); pos += 2;
  const hhi = halfToFloat(dv.getUint16(pos, true)); pos += 2;
  const headB = new Float64Array(nOut);
  for (let i = 0; i < nOut; i++) headB[i] = hlo + (u8[pos++] / 255.0) * (hhi - hlo);

  const plan = tensorPlan(nTok, nFrm);
  const scales = new Float64Array(plan.length);
  for (let i = 0; i < plan.length; i++) { scales[i] = halfToFloat(dv.getUint16(pos, true)); pos += 2; }

  const dm = d * mult;
  const tCount = (name) => {
    if (name === "emb.weight") return activeIds.length * e;
    if (name === "proj.weight") return d * e;
    if (name === "pos.weight") return d * 3;
    if (name.endsWith("dw.weight")) return d * kern;
    if (name.endsWith("p1.weight")) return dm * d;
    if (name.endsWith("p2.weight")) return d * dm;
    if (name.endsWith("p1.bias")) return dm;
    if (name.startsWith("head.weight:")) {
      const [, r0, r1] = name.split(":");
      return (Number(r1) - Number(r0)) * d;
    }
    return d;
  };

  const groupCounts = [0, 0, 0, 0, 0];
  for (const [name, gid] of plan) groupCounts[gid] += tCount(name);

  const groupSpecs = [];
  const groupFreqs = [];
  for (let gid = 0; gid < 5; gid++) {
    const nSyms = 2 * maxQ[gid] + 1;
    const freqs = u8.subarray(pos, pos + nSyms);
    pos += nSyms;
    groupSpecs.push([groupCounts[gid], freqs]);
    groupFreqs.push(Array.from(freqs));
  }
  const headerAndTablesBytes = pos;
  const decodedGroups = ransDecode(u8, pos, groupSpecs);

  const gpos = [0, 0, 0, 0, 0];
  const tensors = Object.create(null);
  const layers = [];
  for (let idx = 0; idx < plan.length; idx++) {
    const [name, gid, isNw] = plan[idx];
    const s = scales[idx];
    const cnt = tCount(name);
    const syms = decodedGroups[gid].subarray(gpos[gid], gpos[gid] + cnt);
    gpos[gid] += cnt;
    const M = maxQ[gid];
    const vals = new Float64Array(cnt);
    let zeros = 0, minV = Infinity, maxV = -Infinity;
    for (let i = 0; i < cnt; i++) {
      const q = syms[i] - M;
      if (q === 0) zeros++;
      let v = q * s;
      if (isNw) v += 1.0;
      vals[i] = v;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    layers.push({ name, group: gid, count: cnt, levels: 2 * M + 1, scale: s, zeroPct: +(100 * zeros / cnt).toFixed(1), min: +minV.toFixed(4), max: +maxV.toFixed(4), sample: Array.from(vals.subarray(0, 6), v => +v.toFixed(4)) });
    if (name === "emb.weight") {
      const full = new Float64Array(V * e);
      for (let r = 0; r < activeIds.length; r++) {
        const dst = activeIds[r] * e, src = r * e;
        for (let c = 0; c < e; c++) full[dst + c] = vals[src + c];
      }
      tensors[name] = full;
    } else {
      tensors[name] = vals;
    }
  }

  // Assemble exact SNT1 float16 blob
  const headW = new Float64Array(nOut * d);
  let hwOff = 0;
  for (const sliceName of ["head.weight:0:1", "head.weight:1:2", "head.weight:2:42", "head.weight:42:66"]) {
    headW.set(tensors[sliceName], hwOff);
    hwOff += tensors[sliceName].length;
  }
  const blk = ["dw.weight", "dw.bias", "n.weight", "n.bias", "p1.weight", "p1.bias", "p2.weight", "p2.bias", "gamma"];
  const chunks = [tensors["emb.weight"], tensors["proj.weight"], tensors["proj.bias"]];
  for (let i = 0; i < nTok; i++) for (const k of blk) chunks.push(tensors[`tok.${i}.${k}`]);
  chunks.push(tensors["dur.weight"], Float64Array.of(durB), tensors["pos.weight"], tensors["pos.bias"]);
  for (let i = 0; i < nFrm; i++) for (const k of blk) chunks.push(tensors[`frm.${i}.${k}`]);
  chunks.push(headW, headB);

  let nWeights = 0;
  for (const c of chunks) nWeights += c.length;
  const snt1 = new Uint8Array(64 + 320 + nWeights * 2);
  const sv = new DataView(snt1.buffer);
  snt1[0] = 83; snt1[1] = 78; snt1[2] = 84; snt1[3] = 49; // "SNT1"
  sv.setUint16(4, 1, true); sv.setUint16(6, 64, true);
  sv.setUint16(8, V, true); sv.setUint16(10, e, true); sv.setUint16(12, d, true);
  sv.setUint16(14, nTok, true); sv.setUint16(16, nFrm, true); sv.setUint16(18, kern, true);
  sv.setUint16(20, mult, true); sv.setUint16(22, nOut, true);
  sv.setUint16(24, hb, true); sv.setUint16(26, nb, true); sv.setUint16(28, nfft, true);
  sv.setUint16(30, flags, true); sv.setUint32(32, nWeights, true); sv.setFloat32(36, 0, true);
  for (let i = 0; i < 80; i++) sv.setFloat32(64 + 4 * i, theta[i], true);
  let wOff = 384;
  for (const c of chunks) {
    for (let i = 0; i < c.length; i++) {
      sv.setUint16(wOff, floatToHalf(c[i]), true);
      wOff += 2;
    }
  }
  return {
    snt1,
    layers,
    info: {
      snq1Bytes: u8.length,
      headerAndTablesBytes,
      ransPayloadBytes: u8.length - headerAndTablesBytes,
      snt1Bytes: snt1.length,
      nWeights,
      storedNumbers: nWeights + 80,
      activePhonemes: activeIds.length,
      vocab: V,
      maxQ,
      thetaBits,
      groupFreqs,
    },
  };
}
