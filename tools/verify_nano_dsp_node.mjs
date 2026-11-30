#!/usr/bin/env node
// Verify web/nano_dsp.js against the Python golden dump (tools/fixtures/nano_dsp_golden, made by
// tools/dump_nano_dsp_golden.py) and measure its real-time factor on 10 s of audio.
//
// Every stage is computed end to end by the JS port (not fed golden intermediates), so a diff is the accumulated
// drift up to that stage. Exits 1 if any stage exceeds its bound.
//
//   node tools/verify_nano_dsp_node.mjs            # verify + benchmark
//   node tools/verify_nano_dsp_node.mjs --no-bench # verify only

import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';

import * as dsp from '../web/nano_dsp.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const FIX = join(ROOT, 'tools/fixtures/nano_dsp_golden');
const index = JSON.parse(readFileSync(join(FIX, 'index.json'), 'utf8'));
const blob = readFileSync(join(FIX, 'golden.bin'));
const buf = blob.buffer.slice(blob.byteOffset, blob.byteOffset + blob.byteLength);

function arr(name) {
  const a = index.arrays[name];
  if (!a) throw new Error(`golden array ${name} missing`);
  const C = { float32: Float32Array, float64: Float64Array, int64: BigInt64Array, uint64: BigUint64Array }[a.dtype];
  if (!C) throw new Error(`unsupported golden dtype ${a.dtype}`);
  return { data: new C(buf, a.offset, a.bytes / C.BYTES_PER_ELEMENT), shape: a.shape, stored: a.dtype, py: a.python_dtype };
}

const rows = [];
let failed = false;
function check(stage, got, want, bound, { exact = false } = {}) {
  if (got.length !== want.length) {
    rows.push([stage, `length ${got.length} != ${want.length}`, '', 'FAIL']);
    failed = true;
    return;
  }
  let max = 0, diffCount = 0;
  for (let i = 0; i < got.length; i++) {
    const d = Math.abs(got[i] - want[i]);
    if (!(d <= max)) max = Number.isNaN(d) ? Infinity : Math.max(max, d);
    if (got[i] !== want[i]) diffCount++;
  }
  const ok = exact ? diffCount === 0 : max <= bound;
  if (!ok) failed = true;
  rows.push([stage, max.toExponential(2), exact ? `exact (${diffCount} differ)` : `< ${bound.toExponential(0)}`, ok ? 'ok' : 'FAIL']);
}

/** Round a JS float64 result to the golden's storage dtype (a float64 Python array stored as float32 here). */
const asStored = (x, g) => (g.stored === 'float32' ? Float32Array.from(x) : x);

const npz = readFileSync(join(ROOT, index.weights));
const w = await dsp.DspWeights.load_npz(new Uint8Array(npz));
const wi = index.weights_info;
if (w.minphase !== wi.minphase || w.mp_noclamp !== wi.mp_noclamp || w.noise_fft !== wi.noise_fft ||
    w.left_halo !== wi.left_halo || w.lookahead !== wi.lookahead || w.harm_bands !== wi.harm_bands) {
  throw new Error(`weights header mismatch: ${JSON.stringify(wi)}`);
}
const SEED = index.seed;

// splitmix64: bit-exact, both against the golden vectors and the BigInt definition
{
  const inp = arr('splitmix64.in').data, out = arr('splitmix64.out').data;
  let bad = 0;
  const M = (1n << 64n) - 1n;
  for (let i = 0; i < inp.length; i++) {
    const got = dsp._splitmix64(inp[i]);
    let z = (inp[i] + 0x9E3779B97F4A7C15n) & M;
    z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & M;
    z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & M;
    z ^= z >> 31n;
    if (got !== out[i] || got !== z) bad++;
  }
  rows.push(['splitmix64 (8 vectors)', String(bad), 'exact', bad ? 'FAIL' : 'ok']);
  if (bad) failed = true;
}

// white noise: frames < 4096 come from Python's complex64 cache (must be bit-identical); later frames float64
{
  const syn = new dsp._Synth(w, SEED), nnb = syn.n_nb;
  const fm2cm = (x, t) => { const o = new Float64Array(x.length); for (let f = 0; f < t; f++) for (let j = 0; j < nnb; j++) o[j * t + f] = x[f * nnb + j]; return o; };
  const c = syn.white(0, 40);
  check('white[0:40] re (complex64)', Float32Array.from(fm2cm(c.re, 40)), arr('white.cached_0_40.re').data, 0, { exact: true });
  check('white[0:40] im (complex64)', Float32Array.from(fm2cm(c.im, 40)), arr('white.cached_0_40.im').data, 0, { exact: true });
  const u = syn.white(4094, 4099);
  check('white[4094:4099] re (cache edge)', fm2cm(u.re, 5), arr('white.4094_4099.re').data, 1e-14);
  check('white[4094:4099] im (cache edge)', fm2cm(u.im, 5), arr('white.4094_4099.im').data, 1e-14);
  // range independence (Python test_noise_is_range_independent)
  const whole = syn.white(0, 300);
  let same = true;
  for (const [lo, hi] of [[0, 1], [127, 131], [200, 300]]) {
    const part = syn.white(lo, hi);
    for (let i = 0; i < part.re.length; i++) {
      if (part.re[i] !== whole.re[lo * nnb + i] || part.im[i] !== whole.im[lo * nnb + i]) same = false;
    }
  }
  rows.push(['white range independence', same ? '0' : 'differs', 'exact', same ? 'ok' : 'FAIL']);
  if (!same) failed = true;
}

// matrices
check('band-interp matrix (harm, f32)', Float32Array.from(dsp._band_interp_matrix(w.harm_bands)), arr('matrix.him').data, 1e-6);
check('min-phase matrix (f32)', Float32Array.from(dsp._minphase_matrix(w.harm_bands)), arr('matrix.mpm').data, 1e-5);
check('noise-interp matrix', dsp._noise_interp_matrix(w.noise_bands, w.noise_fft), arr('matrix.nim').data, 1e-12);

function stream(mel, t, sizes) {
  const s = new dsp.DspStream(w, SEED), outs = [];
  let k = 0, i = 0;
  while (k < t) {
    const b = Math.min(t, k + sizes[i % sizes.length]);
    const chunk = new Float32Array(100 * (b - k));
    for (let c = 0; c < 100; c++) chunk.set(mel.subarray(c * t + k, c * t + b), c * (b - k));
    outs.push(s.push(chunk, b === t));
    k = b; i++;
  }
  const n = outs.reduce((a, o) => a + o.length, 0), cat = new Float32Array(n);
  let p = 0;
  for (const o of outs) { cat.set(o, p); p += o.length; }
  return { cat, sizes: outs.map((o) => o.length) };
}

const HOP = dsp.HOP;
for (const [name, info] of Object.entries(index.cases)) {
  const t = info.frames, n = info.samples;
  const mel = arr(`${name}.mel`).data;
  const h = dsp.controls(w, mel, true, true);
  check(`${name} controls`, h.data, arr(`${name}.controls`).data, 1e-4);
  const syn = new dsp._Synth(w, SEED);
  const fp = syn.frame_params(h);
  check(`${name} f0`, fp.f0, arr(`${name}.f0`).data, 1e-4);
  const ga = arr(`${name}.amp`), gth = arr(`${name}.th`);
  check(`${name} amp`, asStored(fp.amp, ga), ga.data, 1e-4);
  const envT = new Float32Array(fp.env.length), nnb = syn.n_nb;
  for (let f = 0; f < t; f++) for (let j = 0; j < nnb; j++) envT[j * t + f] = fp.env[f * nnb + j];
  check(`${name} env`, envT, arr(`${name}.env`).data, 1e-4);
  check(`${name} th`, asStored(fp.th, gth), gth.data, 1e-4);
  const tab = syn.tables(fp.amp, fp.th, t);
  check(`${name} tables[:${info.table_rows}]`, tab.subarray(0, info.table_rows * (dsp.TABLE + 3)), arr(`${name}.tables`).data, 1e-4);
  // harmonic part, with the phase computed exactly as render()
  const lo = new Int32Array(n), hi = new Int32Array(n), a = new Float64Array(n), phase = new Float64Array(n);
  let cum = 0.0;
  for (let s = 0; s < n; s++) {
    const pos = s / HOP, l = Math.min(Math.floor(pos), t - 1);
    lo[s] = l; hi[s] = Math.min(l + 1, t - 1); a[s] = Math.min(Math.max(pos - l, 0), 1);
    cum += 2.0 * Math.PI * (fp.f0[lo[s]] * (1 - a[s]) + fp.f0[hi[s]] * a[s]) / dsp.SR;
    phase[s] = cum % (2.0 * Math.PI);
  }
  if (index.arrays[`${name}.phase`]) check(`${name} phase`, phase, arr(`${name}.phase`).data, 1e-9);
  const harm = dsp._harm_from_tables(tab, lo, hi, a, phase);
  check(`${name} harmonic part`, harm, arr(`${name}.harm`).data, 1e-3);
  const ola = new dsp._OLA(w.noise_fft);
  ola.set_total(t);
  const wh = syn.white(0, t), spec = { re: new Float64Array(t * nnb), im: new Float64Array(t * nnb) };
  for (let i = 0; i < t * nnb; i++) { spec.re[i] = fp.env[i] * wh.re[i]; spec.im[i] = fp.env[i] * wh.im[i]; }
  const noise = ola.push(spec, t);
  const gn = arr(`${name}.noise`);
  check(`${name} noise part (OLA)`, asStored(noise, gn), gn.data, 1e-3);
  const audio = dsp.render(w, mel, SEED);
  const gAudio = arr(`${name}.audio`).data;
  check(`${name} final audio`, audio, gAudio, 1e-3);
  const st = stream(mel, t, index.stream_schedule);
  check(`${name} DspStream ${index.stream_schedule.join('/')} vs Python stream`, st.cat, arr(`${name}.stream`).data, 1e-3);
  const gs = Array.from(arr(`${name}.stream_sizes`).data, Number);
  const sameSizes = gs.length === st.sizes.length && gs.every((v, i) => v === st.sizes[i]);
  rows.push([`${name} DspStream push sizes`, sameSizes ? 'equal' : `${st.sizes} != ${gs}`, 'exact', sameSizes ? 'ok' : 'FAIL']);
  if (!sameSizes) failed = true;
  for (const sched of [[1], [3, 7], [4, 16], [8, 128], [10000]]) {
    check(`${name} DspStream ${sched.join('/')} vs Python render`, stream(mel, t, sched).cat, gAudio, 1e-3);
  }
}

// extra weight configurations (random weights, deflated float32 npz): the clamp-active FFT min-phase path and the
// theta-only path. Their audio peaks are far above speech level, so the audio bound is relative: 1e-6 * peak
// (float32 resolution is 6e-8 * peak; Python itself computes the clamp path's FFTs in float32).
for (const [name, info] of Object.entries(index.alt_cases)) {
  const wa = await dsp.DspWeights.load_npz(new Uint8Array(readFileSync(join(ROOT, info.weights))));
  if (wa.minphase !== info.minphase || wa.mp_noclamp !== info.mp_noclamp || wa.noise_fft !== info.noise_fft) {
    throw new Error(`${name}: weights header mismatch`);
  }
  const t = info.frames, mel = arr(`${name}.mel`).data;
  check(`${name} controls`, dsp.controls(wa, mel, true, true).data, arr(`${name}.controls`).data, 1e-4);
  const gAudio = arr(`${name}.audio`).data, bound = 1e-6 * Math.max(1, info.audio_peak);
  check(`${name} final audio (peak ${info.audio_peak.toFixed(1)})`, dsp.render(wa, mel, SEED), gAudio, bound);
  for (const sched of [index.stream_schedule, [1], [10000]]) {
    const s = new dsp.DspStream(wa, SEED), outs = [];
    let k = 0, i = 0;
    while (k < t) {
      const b = Math.min(t, k + sched[i % sched.length]);
      const chunk = new Float32Array(100 * (b - k));
      for (let c = 0; c < 100; c++) chunk.set(mel.subarray(c * t + k, c * t + b), c * (b - k));
      outs.push(s.push(chunk, b === t));
      k = b; i++;
    }
    if (sched === index.stream_schedule) {
      const gs = Array.from(arr(`${name}.stream_sizes`).data, Number);
      const same = gs.length === outs.length && gs.every((v, j) => v === outs[j].length);
      rows.push([`${name} DspStream push sizes`, same ? 'equal' : 'differ', 'exact', same ? 'ok' : 'FAIL']);
      if (!same) failed = true;
    }
    const cat = new Float32Array(outs.reduce((x, o) => x + o.length, 0));
    let p = 0;
    for (const o of outs) { cat.set(o, p); p += o.length; }
    // Python's own stream-vs-render gap for this case is info.stream_vs_render_max_abs (float32 rounding)
    check(`${name} DspStream ${sched.join('/')} vs Python render`, cat, gAudio, bound);
  }
}

const width = Math.max(...rows.map((r) => r[0].length));
console.log(`${'stage'.padEnd(width)}  max |diff|   bound              result`);
for (const r of rows) console.log(`${r[0].padEnd(width)}  ${String(r[1]).padEnd(11)}  ${String(r[2]).padEnd(17)}  ${r[3]}`);

if (!process.argv.includes('--no-bench')) {
  // 10 s of audio: the real mel tiled to 938 frames ((938 - 1) * 256 / 24000 = 9.99 s)
  const base = arr('real215.mel').data, bt = index.cases.real215.frames, T = 938;
  const mel = new Float32Array(100 * T);
  for (let c = 0; c < 100; c++) for (let f = 0; f < T; f++) mel[c * T + f] = base[c * bt + (f % bt)];
  const secs = ((T - 1) * HOP) / dsp.SR;
  const time = (fn) => { const t0 = performance.now(); fn(); return (performance.now() - t0) / 1000; };
  const median = (xs) => xs.slice().sort((x, y) => x - y)[xs.length >> 1];
  const runs = 7;
  const r = [], s32 = [], s4 = [];
  for (let i = 0; i < runs; i++) r.push(time(() => dsp.render(w, mel, SEED)));
  for (let i = 0; i < runs; i++) s32.push(time(() => stream(mel, T, [32])));
  for (let i = 0; i < runs; i++) s4.push(time(() => stream(mel, T, [4])));
  console.log(`\nbenchmark: ${secs.toFixed(2)} s of audio (${T} frames), node ${process.version}, ${runs} runs, median`);
  console.log(`  render():            ${(median(r) * 1000).toFixed(1)} ms  RTF ${(median(r) / secs).toFixed(4)}  (first run ${(r[0] * 1000).toFixed(1)} ms)`);
  console.log(`  DspStream 32-frame:  ${(median(s32) * 1000).toFixed(1)} ms  RTF ${(median(s32) / secs).toFixed(4)}`);
  console.log(`  DspStream 4-frame:   ${(median(s4) * 1000).toFixed(1)} ms  RTF ${(median(s4) / secs).toFixed(4)}`);
}

if (failed) {
  console.error('\nFAIL: at least one stage exceeds its bound');
  process.exit(1);
}
console.log('\nPASS');
