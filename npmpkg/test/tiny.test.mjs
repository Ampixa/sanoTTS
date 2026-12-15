// Node test of the tiny voice runtime (web/tiny_voice.js, voice en-hfc-26k) through the BUILT package (dist/, what
// npm ships), against the numpy reference runtime (pypkg/sanotts/nano_tiny.py).
//
//   npm test                                (builds dist/ first)
//   node npmpkg/test/tiny.test.mjs [--src]  (--src: test src/, the in-repo re-exports, instead)
//
// Inputs:
//   - web/voices/en-hfc-26k/: the voice package (meta.json, tiny_f16.bin, piper-phoneme-config.json);
//   - mcu/test/fixtures/en_hfc_26k/<row>.npz + index.json: ids, logd, dur, ctl [T, 66] of the float32 reference
//     run of the float16 weights, and audio from nano_tiny.synthesize_ids (seed 7). The .npz files are git-ignored
//     (*.npz); regenerate the audio with tools/make_tiny_audio_golden.py;
//   - tools/fixtures/en_hfc_26k_ids/rows.json: Piper 1.8.0 ids (pads removed) of the 388 held-out rows of the
//     English held-out set, for text -> ids parity.
//
// Gates: durations identical; controls max |diff| < 2e-3; audio correlation >= 0.999 and max |diff| < 1e-3 vs
// numpy; streamed pieces concatenate to the whole render (max |diff| < 1e-5); text -> ids exact on the fixture
// sentences and on every held-out row; malformed blobs, a wrong sha256 and out-of-range ids are refused.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath, pathToFileURL } from 'node:url';

const PKG = join(dirname(fileURLToPath(import.meta.url)), '..');
const ROOT = join(PKG, '..');
const useSrc = process.argv.includes('--src');
const LIB = join(PKG, useSrc ? 'src' : 'dist');
const RUNTIME_DIR = useSrc ? join(ROOT, 'web') : join(PKG, 'dist');
const ENTRY = join(LIB, 'index.js');
if (!existsSync(ENTRY)) throw new Error(`${ENTRY} is missing: run \`npm run build\` first`);
const { SanoTTS, synthesizeStream, KNOWN_VOICES, isTinyMeta, DEFAULT_NANO_SEED } = await import(pathToFileURL(ENTRY));
const tiny = await import(pathToFileURL(join(LIB, 'tiny_voice.js')));
const { parseNpz } = await import(pathToFileURL(join(LIB, 'nano_dsp.js')));
const { render_controls } = await import(pathToFileURL(join(LIB, 'nano_dsp.js')));

const KEY = 'en-hfc-26k';
const VOICE = join(ROOT, 'web/voices', KEY);
const FIX = join(ROOT, 'mcu/test/fixtures/en_hfc_26k');
const IDS_FIX = join(ROOT, 'tools/fixtures/en_hfc_26k_ids/rows.json');
const GATE = { ctl: 2e-3, corr: 0.999, audio: 1e-3, stream: 1e-5 };

const meta = JSON.parse(readFileSync(join(VOICE, 'meta.json'), 'utf8'));
const blob = new Uint8Array(readFileSync(join(VOICE, meta.model)));
const results = [];
const row = (name, value, bound, ok) => { results.push([name, value, bound, ok ? 'ok' : 'FAIL']); return ok; };
let failed = false;
const gate = (name, value, bound, ok) => { if (!row(name, value, bound, ok)) failed = true; };

// ---------------------------------------------------------------------------------------- package + blob header
assert.ok(isTinyMeta(meta), 'meta.json is a runtime "tiny" piper-espeak voice');
assert.ok(KNOWN_VOICES.some((v) => v.key === KEY), `${KEY} is in KNOWN_VOICES`);
assert.equal(blob.length, meta.model_bytes);
assert.equal(createHash('sha256').update(blob).digest('hex'), meta.model_sha256, 'web/voices copy matches meta.json');
const w = tiny.parse_blob(blob);
assert.equal(w.n_weights, 26435);
assert.equal(w.n_weights, meta.params);
assert.equal(tiny.stored_numbers(w), meta.stored_numbers);
assert.deepEqual([w.vocab, w.e, w.d, w.kern, w.mult, w.tok.length, w.frm.length], [166, 8, 40, 5, 1, 3, 3]);

// round half to even, as numpy
for (const [v, want] of [[0.5, 0], [1.5, 2], [2.5, 2], [3.5, 4], [2.4999999, 2], [2.5000001, 3], [-0.5, 0], [-1.5, -2], [7, 7]]) {
  assert.equal(tiny.roundHalfEven(v), want, `roundHalfEven(${v})`);
}

// plain-JS SHA-256 (the insecure-origin fallback) against node:crypto
for (const n of [0, 1, 55, 56, 63, 64, 65, 119, 120, 1000]) {
  const b = new Uint8Array(n).map((_, i) => (i * 131 + 7) & 255);
  assert.equal(tiny.sha256HexSync(b), createHash('sha256').update(b).digest('hex'), `sha256HexSync of ${n} bytes`);
}
assert.equal(tiny.sha256HexSync(blob), meta.model_sha256, 'sha256HexSync of the model');

// ------------------------------------------------------------------------------------------- golden rows (numpy)
const index = JSON.parse(readFileSync(join(FIX, 'index.json'), 'utf8'));
const npz = {};
for (const r of index.rows) {
  const p = join(FIX, `${r.name}.npz`);
  if (!existsSync(p)) throw new Error(`${p} is missing (git-ignored *.npz): rerun tools/make_tiny_audio_golden.py`);
  npz[r.name] = await parseNpz(readFileSync(p));
  for (const k of ['ids', 'logd', 'dur', 'ctl', 'audio']) assert.ok(k in npz[r.name], `${r.name}.npz has ${k}`);
}

const maxAbs = (a, b) => {
  if (a.length !== b.length) return Infinity;
  let m = 0;
  for (let i = 0; i < a.length; i++) { const d = Math.abs(a[i] - b[i]); if (!(d <= m)) m = Number.isNaN(d) ? Infinity : d; }
  return m;
};
const corr = (a, b) => {
  let sa = 0, sb = 0;
  for (let i = 0; i < a.length; i++) { sa += a[i]; sb += b[i]; }
  const ma = sa / a.length, mb = sb / b.length;
  let ab = 0, aa = 0, bb = 0;
  for (let i = 0; i < a.length; i++) { const x = a[i] - ma, y = b[i] - mb; ab += x * y; aa += x * x; bb += y * y; }
  return ab / Math.sqrt(aa * bb);
};
const rms = (a) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * a[i]; return Math.sqrt(s / a.length); };
const concat = (parts) => {
  const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
};

let worst = { logd: 0, ctl: 0, audio: 0, synth: 0, stream: 0, corr: 1, rmsDev: 0 };
let durRowsExact = 0, synthSeconds = 0, audioSeconds = 0;
for (const r of index.rows) {
  const z = npz[r.name];
  const ids = z.ids.data;
  const { x, logd, dur } = tiny.durations(w, ids);
  const durOk = dur.length === z.dur.data.length && dur.every((v, i) => v === z.dur.data[i]);
  if (durOk) durRowsExact++;
  worst.logd = Math.max(worst.logd, maxAbs(logd, z.logd.data));
  const h = tiny.controls(w, x, z.dur.data.map(Number));
  assert.deepEqual(z.ctl.shape, [h.rows, 66], `${r.name}: control shape`);
  worst.ctl = Math.max(worst.ctl, maxAbs(h.data, z.ctl.data));

  const t0 = performance.now();
  const audio = tiny.synthesize_ids(w, ids, { seed: 7 });
  synthSeconds += (performance.now() - t0) / 1000;
  audioSeconds += audio.length / 24000;
  const want = z.audio.data;
  assert.equal(audio.length, (r.frames - 1) * 256, `${r.name}: (frames - 1) * 256 samples`);
  assert.equal(audio.length, want.length, `${r.name}: audio length vs numpy`);
  worst.audio = Math.max(worst.audio, maxAbs(audio, want));
  worst.corr = Math.min(worst.corr, corr(audio, want));
  worst.rmsDev = Math.max(worst.rmsDev, Math.abs(rms(audio) / rms(want) - 1));
  // the synth alone, fed the reference controls: isolates nano_dsp's render_controls from the network
  const synthOnly = render_controls(w.synth, { data: Float64Array.from(z.ctl.data), rows: h.rows }, 7);
  worst.synth = Math.max(worst.synth, maxAbs(synthOnly, want));
  // streaming: the pieces concatenate to the whole render, for several chunkings
  for (const [firstChunkFrames, chunkFrames] of [[1, 1], [4, 128], [3, 7]]) {
    const parts = [...tiny.stream_ids(w, ids, { seed: 7, firstChunkFrames, chunkFrames })];
    assert.ok(parts.length > 1 && parts.every((p) => p.length > 0), `${r.name}: streamed in non-empty pieces`);
    const cat = concat(parts);
    assert.equal(cat.length, audio.length, `${r.name} (${firstChunkFrames}, ${chunkFrames}): stream length`);
    worst.stream = Math.max(worst.stream, maxAbs(cat, audio));
  }
}
const nRows = index.rows.length;
gate(`durations identical (${nRows} sentences)`, `${durRowsExact}/${nRows}`, 'all', durRowsExact === nRows);
row('log durations max |diff|', worst.logd.toExponential(2), '(report)', true);
gate('controls max |diff| vs reference', worst.ctl.toExponential(2), `< ${GATE.ctl}`, worst.ctl < GATE.ctl);
gate('audio min correlation vs numpy', worst.corr.toFixed(8), `>= ${GATE.corr}`, worst.corr >= GATE.corr);
gate('audio max |diff| vs numpy', worst.audio.toExponential(2), `< ${GATE.audio}`, worst.audio < GATE.audio);
row('audio max |RMS ratio - 1| vs numpy', worst.rmsDev.toExponential(2), '(report)', true);
gate('synth alone (reference controls) max |diff|', worst.synth.toExponential(2), `< ${GATE.audio}`, worst.synth < GATE.audio);
gate('stream == whole render max |diff|', worst.stream.toExponential(2), `< ${GATE.stream}`, worst.stream < GATE.stream);
row('real-time factor, whole render (node)', `${(synthSeconds / audioSeconds).toFixed(4)} (${(audioSeconds / synthSeconds).toFixed(1)}x faster than real time, ${audioSeconds.toFixed(2)} s audio)`, '(report)', true);

// ----------------------------------------------------------------------- text -> ids, through the public API
const BASE = 'https://voices.test/';
const realFetch = globalThis.fetch;
globalThis.fetch = async (url) => {
  const u = String(url);
  if (!u.startsWith(BASE)) return new Response('not found', { status: 404 });
  const path = join(ROOT, 'web', decodeURIComponent(u.slice(BASE.length)));
  if (!existsSync(path)) return new Response('not found', { status: 404 });
  return new Response(readFileSync(path));
};
// The Emscripten glue is UMD (CommonJS under Node); see piper_nano.test.mjs for why it is imported from web/.
const { default: SaanoG2PPiper18 } = await import(pathToFileURL(join(ROOT, 'web', 'snt_g2p_piper18.js')));
const piperG2P = await SaanoG2PPiper18({ locateFile: (n) => join(RUNTIME_DIR, n), print: () => {}, printErr: () => {} });
const tts = new SanoTTS({ G2P: null, Voice: null, assetBase: BASE, piperG2P });
const tLoad = performance.now();
const bundle = await tts.loadVoice(KEY, { voiceBase: BASE });
const loadMs = performance.now() - tLoad;
const voice = bundle.voice;
assert.ok(voice && typeof voice.sentences === 'function', 'loadVoice returns a playable tiny voice');

let fixIds = 0;
for (const r of index.rows) {
  const got = voice.sentences(r.text)[r.sentence];
  const want = Array.from(npz[r.name].ids.data);
  if (got && got.length === want.length && got.every((v, i) => v === want[i])) fixIds++;
  else console.log(`ids differ for ${r.name} (${JSON.stringify(r.text)} sentence ${r.sentence}):\n  js   ${JSON.stringify(got)}\n  want ${JSON.stringify(want)}`);
}
gate(`text -> ids, fixture sentences (${nRows})`, `${fixIds}/${nRows}`, 'all', fixIds === nRows);
const held = JSON.parse(readFileSync(IDS_FIX, 'utf8'));
const miss = [];
for (const r of held) {
  const got = voice.sentences(r.text).flat();
  if (!(got.length === r.ids.length && got.every((v, i) => v === r.ids[i]))) miss.push(r.id);
}
for (const id of miss.slice(0, 5)) console.log(`held-out ids differ: ${id}`);
gate(`text -> ids, Piper 1.8.0 held-out rows (${held.length})`, `${held.length - miss.length}/${held.length}`, 'all', miss.length === 0);

// --------------------------------------------------------------- engine semantics through SanoTTS.synthesize
const TEXT = 'Hello! I am a tiny voice living in your browser.';
const tE = performance.now();
const res = await tts.synthesize(TEXT, { voice: KEY, voiceBase: BASE, maxSeconds: 30 });
const e2eMs = performance.now() - tE;
assert.equal(res.sampleRate, 24000);
const sents = voice.sentences(TEXT);
assert.equal(res.phonemeCount, sents.reduce((n, s) => n + s.length, 0));
const byIds = concat(sents.map((s) => voice.synthesizeIds(s)));
gate('SanoTTS.synthesize == per-sentence synthesizeIds (DEFAULT_NANO_SEED, clipped)', maxAbs(res.samples, byIds).toExponential(2),
  `< ${GATE.stream}`, maxAbs(res.samples, byIds) < GATE.stream);
assert.ok(res.samples.every((v) => v >= -1 && v <= 1), 'engine output is clipped to [-1, 1]');
const raw = concat(sents.map((s) => tiny.synthesize_ids(w, s, { seed: DEFAULT_NANO_SEED })));
assert.ok(maxAbs(res.samples, raw.map((v) => Math.min(1, Math.max(-1, v)))) < GATE.stream, 'engine seed is DEFAULT_NANO_SEED');
const pieces = [];
let firstMs = null;
const tS = performance.now();
for await (const p of synthesizeStream(tts, TEXT, { voice: KEY, voiceBase: BASE })) {
  if (firstMs === null) firstMs = performance.now() - tS;
  pieces.push(p.samples);
}
assert.ok(pieces.length > 2, 'synthesizeStream yields pieces');
assert.equal(pieces[0].length, 768, 'first piece is 4 frames minus the iSTFT centre padding (768 samples)');
assert.deepEqual(concat(pieces), res.samples, 'synthesizeStream concatenates to synthesize');
row('SanoTTS end to end', `${TEXT.length} chars -> ${(res.samples.length / 24000).toFixed(2)} s in ${e2eMs.toFixed(1)} ms; first streamed piece after ${firstMs.toFixed(1)} ms; voice load ${loadMs.toFixed(1)} ms`, '(report)', true);

// ------------------------------------------------------------------------------------------------ refusals
const refuse = (name, fn, re) => { assert.throws(fn, re, name); row(`refuses: ${name}`, 'thrown', '', true); };
const patched = (f) => { const b = blob.slice(); f(b, new DataView(b.buffer)); return b; };
refuse('bad magic', () => tiny.parse_blob(patched((b) => { b[0] = 0x58; })), /magic/);
refuse('truncated blob', () => tiny.parse_blob(blob.subarray(0, blob.length - 2)), /header says/);
refuse('blob shorter than the header', () => tiny.parse_blob(blob.subarray(0, 100)), /shorter/);
refuse('trailing bytes', () => tiny.parse_blob(new Uint8Array([...blob, 0, 0])), /header says/);
refuse('version 2', () => tiny.parse_blob(patched((_, dv) => dv.setUint16(4, 2, true))), /version/);
refuse('n_out 65', () => tiny.parse_blob(patched((_, dv) => dv.setUint16(22, 65, true))), /output size/);
refuse('even kernel', () => tiny.parse_blob(patched((_, dv) => dv.setUint16(18, 4, true))), /dimensions/);
refuse('unknown flag', () => tiny.parse_blob(patched((_, dv) => dv.setUint16(30, 7, true))), /flag/);
refuse('non-zero reserved byte', () => tiny.parse_blob(patched((b) => { b[50] = 1; })), /reserved/);
refuse('dimensions disagree with n_weights', () => tiny.parse_blob(patched((_, dv) => dv.setUint16(8, 167, true))), /weights/);
refuse('NaN weight', () => tiny.parse_blob(patched((_, dv) => dv.setUint16(384 + 100, 0x7e00, true))), /not finite/);
refuse('not bytes', () => tiny.parse_blob('SNT1'), /ArrayBuffer/);
refuse('id out of range (166)', () => tiny.synthesize_ids(w, [1, 166, 2]), /out of range/);
refuse('negative id', () => tiny.synthesize_ids(w, [1, -1, 2]), /out of range/);
refuse('non-integer id', () => tiny.synthesize_ids(w, [1, 2.5, 2]), /not an integer/);
refuse('empty ids', () => tiny.synthesize_ids(w, []), /non-empty/);
refuse('length scale 0', () => tiny.synthesize_ids(w, [1, 2], { lengthScale: 0 }), /length scale/);
refuse('negative seed', () => tiny.synthesize_ids(w, [1, 2], { seed: -1 }), /seed/);
refuse('chunk sizes', () => [...tiny.stream_ids(w, [1, 2], { firstChunkFrames: 8, chunkFrames: 4 })], /chunk/);
const readVoiceFile = async (n) => new Uint8Array(readFileSync(join(VOICE, n)));
await assert.rejects(tiny.loadTinyVoice({ meta: { ...meta, model_sha256: '0'.repeat(64) }, readFile: readVoiceFile }), /sha256/);
row('refuses: wrong model_sha256 in meta.json', 'rejected', '', true);
await assert.rejects(tiny.loadTinyVoice({ meta: { ...meta, model_bytes: meta.model_bytes + 2 }, readFile: readVoiceFile }), /bytes/);
row('refuses: wrong model_bytes in meta.json', 'rejected', '', true);
await assert.rejects(tiny.loadTinyVoice({ meta: { ...meta, params: 26436 }, readFile: readVoiceFile }), /disagrees/);
row('refuses: meta.json params disagree with the blob', 'rejected', '', true);
await assert.rejects(tiny.loadTinyVoice({ meta: { ...meta, model_sha256: undefined }, readFile: readVoiceFile }), /model_sha256/);
row('refuses: meta.json without model_sha256', 'rejected', '', true);
// through the public API: a tampered meta.json is refused, not played
const bad = new SanoTTS({ G2P: null, Voice: null, assetBase: BASE, piperG2P });
const okFetch = globalThis.fetch;
globalThis.fetch = async (url) => (String(url).endsWith(`${KEY}/meta.json`)
  ? new Response(JSON.stringify({ ...meta, model_sha256: 'f'.repeat(64) })) : okFetch(url));
await assert.rejects(bad.synthesize('Hello.', { voice: KEY, voiceBase: BASE }), /sha256/);
row('refuses: SanoTTS.synthesize with a tampered meta.json', 'rejected', '', true);
// loadTinyVoiceFromUrl: the same package from a base URL, ids only (no g2p)
globalThis.fetch = okFetch;
const fromUrl = await tiny.loadTinyVoiceFromUrl(`${BASE}voices/${KEY}/`);
assert.throws(() => fromUrl.sentences('Hello.'), /g2p/);
assert.deepEqual(fromUrl.synthesizeIds(sents[0]), voice.synthesizeIds(sents[0]), 'loadTinyVoiceFromUrl voice == SanoTTS voice');
globalThis.fetch = realFetch;

const width = Math.max(...results.map((r) => r[0].length));
for (const [name, value, bound, status] of results) console.log(`${name.padEnd(width)}  ${String(value)}  ${bound}  ${status}`);
if (failed) {
  console.error(`npm tiny ${KEY} (${useSrc ? 'src' : 'dist'}): FAIL`);
  process.exit(1);
}
console.log(`npm tiny ${KEY} (${useSrc ? 'src' : 'dist'}): PASS`);
