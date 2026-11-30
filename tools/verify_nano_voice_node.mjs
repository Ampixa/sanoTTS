#!/usr/bin/env node
// End-to-end check of a meta.json-driven nano voice in JS (web/nano_piper_voice.js, nano_front.js, nano_dsp.js,
// piper_front.js + snt_g2p_piper18) against the Python package (tools/fixtures/<voice>_golden, made by
// tools/dump_nano_voice_golden.py from the Piper 1.8 held-out manifest), then time-to-first-audio and RTF.
//
//   node tools/verify_nano_voice_node.mjs [--voice french-nano] [--fixture DIR] [--no-bench] [--wav OUT.wav]
//
// The fixture defaults to tools/fixtures/<voice with - replaced by _>_golden. Its rows.json holds every held-out
// row (text, Python ids, Python durations); golden.bin holds mel and audio for the rows listed in index.json cases.
//
// Exits 1 on any failed gate: text -> ids exact on every row, durations identical on every row, mel max |diff|
// < 1e-3, audio max |diff| < 1e-3 (JS stream and JS whole render vs Python's engine-path stream), JS stream ==
// JS whole render < 1e-5.

import { createHash } from 'node:crypto';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { performance } from 'node:perf_hooks';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const KEY = opt('--voice', 'french-nano');
const VOICE = join(ROOT, 'web/voices', KEY);
const FIX = opt('--fixture', join(ROOT, 'tools/fixtures', KEY.replace(/-/g, '_') + '_golden'));
const wavOut = args.includes('--wav') ? args[args.indexOf('--wav') + 1] : null;

const t0Cold = performance.now();
const { default: SaanoG2PPiper18 } = await import(pathToFileURL(join(ROOT, 'web/snt_g2p_piper18.js')));
const { loadPiperNanoVoice, DEFAULT_NANO_SEED } = await import('../web/nano_piper_voice.js');
const { duration_forward, acoustic_plan, acoustic_frames } = await import('../web/nano_front.js');
const { render } = await import('../web/nano_dsp.js');

const g2p = await SaanoG2PPiper18({ locateFile: (n) => join(ROOT, 'web', n), print: () => {}, printErr: () => {} });
const meta = JSON.parse(readFileSync(join(VOICE, 'meta.json'), 'utf8'));
const voice = await loadPiperNanoVoice({ meta, g2p, readFile: async (n) => new Uint8Array(readFileSync(join(VOICE, n))) });
const coldLoadMs = performance.now() - t0Cold;

const index = JSON.parse(readFileSync(join(FIX, 'index.json'), 'utf8'));
for (const [k, file] of [['front_sha256', meta.front], ['header_sha256', meta.offsets_header], ['dsp_sha256', meta.dsp_decoder]]) {
  const got = createHash('sha256').update(readFileSync(join(VOICE, file))).digest('hex');
  if (index[k] && index[k] !== got) throw new Error(`fixture ${FIX} was made from a different ${file} (${index[k]} != ${got})`);
}
const rows = JSON.parse(readFileSync(join(FIX, 'rows.json'), 'utf8'));
const blob = readFileSync(join(FIX, 'golden.bin'));
const f32 = (name) => {
  const a = index.arrays[name];
  if (!a) throw new Error(`golden array ${name} missing`);
  return new Float32Array(blob.buffer.slice(blob.byteOffset + a.offset, blob.byteOffset + a.offset + a.bytes));
};
if (index.seed !== DEFAULT_NANO_SEED.toString()) throw new Error(`golden seed ${index.seed} != ${DEFAULT_NANO_SEED}`);

let failed = false;
const report = [];
const gate = (name, value, ok, bound) => { report.push([name, value, bound, ok ? 'ok' : 'FAIL']); if (!ok) failed = true; };
const maxAbs = (a, b) => {
  if (a.length !== b.length) return Infinity;
  let m = 0;
  for (let i = 0; i < a.length; i++) { const d = Math.abs(a[i] - b[i]); if (!(d <= m)) m = Number.isNaN(d) ? Infinity : d; }
  return m;
};

// 1. text -> ids, every row (Piper 1.8 ids with pads removed)
let idsExact = 0;
const idMiss = [];
for (const r of rows) {
  const got = voice.sentences(r.text).flat();
  if (got.length === r.ids.length && got.every((v, i) => v === r.ids[i])) idsExact++;
  else idMiss.push(r.id);
}
// known_id_mismatches.json (optional, in the fixture): { "<row id>": "why" } for rows whose JS ids are known to
// differ from the reference. They are listed, not failed; any other mismatch fails, and a known row that now
// matches is reported so the file can be trimmed.
const knownPath = join(FIX, 'known_id_mismatches.json');
const known = existsSync(knownPath) ? JSON.parse(readFileSync(knownPath, 'utf8')) : {};
const unexpected = idMiss.filter((id) => !(id in known));
const fixedKnown = Object.keys(known).filter((id) => !idMiss.includes(id));
gate(`text -> ids exact (${rows.length} rows)`, `${idsExact}/${rows.length}` + (idMiss.length ? ` (${idMiss.length - unexpected.length} known)` : ''),
  unexpected.length === 0, 'all but known');
for (const id of idMiss.filter((x) => x in known)) console.log(`known id mismatch ${id}: ${known[id]}`);
for (const id of fixedKnown) console.log(`known id mismatch ${id} now matches: remove it from ${knownPath}`);

// 2. durations, every row (from the manifest ids, so a G2P miss cannot hide a duration miss)
let durExact = 0, tokDiff = 0, frameDiffRows = 0;
const fw = voice.frontWeights;
for (const r of rows) {
  const d = duration_forward(fw, r.ids);
  let same = d.length === r.durations.length;
  for (let i = 0; i < d.length; i++) if (d[i] !== r.durations[i]) { same = false; tokDiff++; }
  if (same) durExact++; else frameDiffRows++;
}
gate(`durations identical (${rows.length} rows)`, `${durExact}/${rows.length} (${tokDiff} tokens differ)`, durExact === rows.length, 'all');

// 3. mel and audio on the three dumped rows
const byId = new Map(rows.map((r) => [r.id, r]));
for (const [id, c] of Object.entries(index.cases)) {
  const r = byId.get(id);
  const d = duration_forward(fw, r.ids);
  const plan = acoustic_plan(fw, r.ids, d);
  const mel = acoustic_frames(fw, plan, 0, plan.frames);
  gate(`${id} mel [100, ${c.frames}]`, maxAbs(mel, f32(`${id}.mel`)).toExponential(2), maxAbs(mel, f32(`${id}.mel`)) < 1e-3, '< 1e-3');
  const parts = [...voice.streamIds(r.ids)];
  const stream = new Float32Array(parts.reduce((a, p) => a + p.length, 0));
  let o = 0;
  for (const p of parts) { stream.set(p, o); o += p.length; }
  const py = f32(`${id}.stream`);
  const dStream = maxAbs(stream, py);
  gate(`${id} audio, JS stream vs Python (${c.samples} samples)`, dStream.toExponential(2), dStream < 1e-3, '< 1e-3');
  gate(`${id} first piece / pieces`, `${parts[0].length} / ${parts.length}`, parts[0].length === c.first_piece && parts.length === c.pieces, 'equal');
  const whole = render(voice.dspWeights, mel, DEFAULT_NANO_SEED).map((v) => Math.min(1, Math.max(-1, v)));
  const dWhole = maxAbs(whole, py), dSW = maxAbs(stream, whole);
  gate(`${id} audio, JS whole render vs Python stream`, dWhole.toExponential(2), dWhole < 1e-3, '< 1e-3');
  gate(`${id} JS stream == JS whole render`, dSW.toExponential(2), dSW < 1e-5, '< 1e-5');
}

const w = Math.max(...report.map((x) => x[0].length));
for (const [n, v, b, s] of report) console.log(`${n.padEnd(w)}  ${String(v).padEnd(26)} ${String(b).padEnd(8)} ${s}`);
if (unexpected.length) console.log(`unexpected id mismatches: ${unexpected.slice(0, 10).join(', ')}`);

if (!args.includes('--no-bench')) {
  const text = Object.keys(index.cases).map((id) => byId.get(id).text).join(' '); // the dumped held-out rows
  const median = (xs) => xs.slice().sort((a, b) => a - b)[xs.length >> 1];
  const ttfa = [], total = [];
  let secs = 0, wav = null;
  for (let run = 0; run < 7; run++) {
    const t0 = performance.now();
    let first = null, n = 0;
    const parts = [];
    for (const p of voice.stream(text)) {
      if (first === null) first = performance.now() - t0;
      n += p.samples.length; parts.push(p.samples);
    }
    ttfa.push(first); total.push(performance.now() - t0); secs = n / voice.sampleRate;
    if (run === 0) { wav = new Float32Array(n); let o = 0; for (const p of parts) { wav.set(p, o); o += p.length; } }
  }
  let ss = 0, peak = 0;
  for (const v of wav) { ss += v * v; peak = Math.max(peak, Math.abs(v)); }
  console.log(`\n${KEY} benchmark (node ${process.version}, 7 runs, median): ${secs.toFixed(2)} s of audio, ${Object.keys(index.cases).length} held-out rows as one text`);
  console.log(`  cold load (g2p module + 11.6 MB espeak data + weights): ${coldLoadMs.toFixed(0)} ms`);
  console.log(`  time to first audio (text -> first 768 samples): ${median(ttfa).toFixed(1)} ms (first run ${ttfa[0].toFixed(1)} ms)`);
  console.log(`  whole text: ${median(total).toFixed(1)} ms, RTF ${(median(total) / 1000 / secs).toFixed(4)}`);
  console.log(`  output: rms ${Math.sqrt(ss / wav.length).toFixed(4)}, peak ${peak.toFixed(3)}, ${wav.length} samples`);
  if (wavOut) {
    const n = wav.length, buf = Buffer.alloc(44 + 2 * n);
    buf.write('RIFF', 0); buf.writeUInt32LE(36 + 2 * n, 4); buf.write('WAVEfmt ', 8); buf.writeUInt32LE(16, 16);
    buf.writeUInt16LE(1, 20); buf.writeUInt16LE(1, 22); buf.writeUInt32LE(voice.sampleRate, 24);
    buf.writeUInt32LE(voice.sampleRate * 2, 28); buf.writeUInt16LE(2, 32); buf.writeUInt16LE(16, 34);
    buf.write('data', 36); buf.writeUInt32LE(2 * n, 40);
    for (let i = 0; i < n; i++) buf.writeInt16LE(Math.round(Math.max(-1, Math.min(1, wav[i])) * 32767), 44 + 2 * i);
    writeFileSync(wavOut, buf);
    console.log(`  wrote ${wavOut}`);
  }
}

voice.dispose();
if (failed) { console.error('\nFAIL'); process.exit(1); }
console.log('\nPASS');
