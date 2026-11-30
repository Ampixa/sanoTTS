// Node test of the npm package's nano voice path, through the public API of the BUILT package (dist/, what npm
// ships): SanoTTS.synthesize / synthesizeStream route each voice from its meta.json to nano_piper_voice.js, and
// the audio must match the Python package (the engine path) on held-out rows.
//
//   npm test                                  (builds dist/ first)
//   node npmpkg/test/piper_nano.test.mjs [--src]   (--src: test src/, the in-repo re-exports, instead)
//
// Golden data: tools/fixtures/nano_front_golden (german-nano) and tools/fixtures/<voice>_golden (the others).
// golden.bin is git-ignored; regenerate it with the command in each fixture's README.md. fetch() is served from
// web/ in the repo, and the snt_g2p_piper18 module is handed in directly (the package injects it as a <script> in
// a browser, which Node has no DOM for), loaded from dist/ unless --src.

import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const PKG = join(dirname(fileURLToPath(import.meta.url)), '..');
const ROOT = join(PKG, '..');
const useSrc = process.argv.includes('--src');
const ENTRY = join(PKG, useSrc ? 'src' : 'dist', 'index.js');
const RUNTIME_DIR = useSrc ? join(ROOT, 'web') : join(PKG, 'dist');
if (!existsSync(ENTRY)) throw new Error(`${ENTRY} is missing: run \`npm run build\` first`);
const { SanoTTS, synthesizeStream, isPiperNanoMeta, KNOWN_VOICES } = await import(pathToFileURL(ENTRY));

const BASE = 'https://voices.test/';
globalThis.fetch = async (url) => {
  const u = String(url);
  if (!u.startsWith(BASE)) return new Response('not found', { status: 404 });
  const path = join(ROOT, 'web', decodeURIComponent(u.slice(BASE.length)));
  if (!existsSync(path)) return new Response('not found', { status: 404 });
  return new Response(readFileSync(path));
};

// The Emscripten glue is UMD (CommonJS under Node). Inside the package's "type": "module" scope Node would parse
// dist/snt_g2p_piper18.js as ESM, so the glue is imported from web/; build.mjs has already checked that the dist/
// copy is byte-identical, and the wasm and data are loaded from RUNTIME_DIR.
const { default: SaanoG2PPiper18 } = await import(pathToFileURL(join(ROOT, 'web', 'snt_g2p_piper18.js')));
const piperG2P = await SaanoG2PPiper18({ locateFile: (n) => join(RUNTIME_DIR, n), print: () => {}, printErr: () => {} });
const tts = new SanoTTS({ G2P: null, Voice: null, assetBase: BASE, piperG2P });

const VOICES = [
  ['german-nano', 'nano_front_golden'],
  ['french-nano', 'french_nano_golden'],
  ['spanish-nano', 'spanish_nano_golden'],
  ['italian-nano', 'italian_nano_golden'],
  ['vietnamese-nano', 'vietnamese_nano_golden'],
  ['russian-nano', 'russian_nano_golden'],
  ['hindi-nano', 'hindi_nano_golden'],
];

for (const [key, fixture] of VOICES) {
  const meta = JSON.parse(readFileSync(join(ROOT, 'web/voices', key, 'meta.json'), 'utf8'));
  assert.ok(isPiperNanoMeta(meta), `${key} meta.json is a piper-espeak + dsp_decoder voice`);
  assert.ok(KNOWN_VOICES.some((v) => v.key === key), `${key} is in KNOWN_VOICES`);
  const FIX = join(ROOT, 'tools/fixtures', fixture);
  if (!existsSync(join(FIX, 'golden.bin'))) throw new Error(`${FIX}/golden.bin is missing (git-ignored): see its README.md`);
  const index = JSON.parse(readFileSync(join(FIX, 'index.json'), 'utf8'));
  const rows = new Map(JSON.parse(readFileSync(join(FIX, 'rows.json'), 'utf8')).map((r) => [r.id, r]));
  const blob = readFileSync(join(FIX, 'golden.bin'));
  let worst = 0;
  for (const id of Object.keys(index.cases)) {
    const a = index.arrays[`${id}.stream`];
    const want = new Float32Array(blob.buffer.slice(blob.byteOffset + a.offset, blob.byteOffset + a.offset + a.bytes));
    const { text } = rows.get(id);
    const r = await tts.synthesize(text, { voice: key, voiceBase: BASE, maxSeconds: 30 });
    assert.equal(r.sampleRate, 24000);
    assert.equal(r.samples.length, want.length, `${key} ${id}: length`);
    let d = 0;
    for (let i = 0; i < want.length; i++) d = Math.max(d, Math.abs(r.samples[i] - want[i]));
    assert.ok(d < 1e-3, `${key} ${id}: max |diff| ${d} vs Python`);
    worst = Math.max(worst, d);
    // the stream concatenates to synthesize()
    const parts = [];
    for await (const p of synthesizeStream(tts, text, { voice: key, voiceBase: BASE })) parts.push(p.samples);
    assert.ok(parts.length > 1 && parts[0].length === index.cases[id].first_piece, `${key} ${id}: streamed in pieces`);
    const cat = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
    let o = 0;
    for (const p of parts) { cat.set(p, o); o += p.length; }
    assert.deepEqual(cat, r.samples, `${key} ${id}: stream == synthesize`);
  }
  console.log(`npm ${key} (${useSrc ? 'src' : 'dist'}): PASS (${Object.keys(index.cases).length} held-out rows, max |diff| vs Python ${worst.toExponential(2)})`);
}

// a wrong sha256 in meta.json is refused rather than played
const meta = JSON.parse(readFileSync(join(ROOT, 'web/voices/german-nano/meta.json'), 'utf8'));
const bad = new SanoTTS({ G2P: null, Voice: null, assetBase: BASE, piperG2P });
const realFetch = globalThis.fetch;
globalThis.fetch = async (url) => {
  if (String(url).endsWith('german-nano/meta.json')) return new Response(JSON.stringify({ ...meta, front_sha256: '0'.repeat(64) }));
  return realFetch(url);
};
await assert.rejects(bad.synthesize('Hallo.', { voice: 'german-nano', voiceBase: BASE }), /sha256/);
globalThis.fetch = realFetch;
console.log('npm sha256 refusal: PASS');
