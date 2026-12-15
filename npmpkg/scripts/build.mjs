#!/usr/bin/env node
// Builds npmpkg/dist/, the only directory the published package ships ("files": ["dist"]).
//
//   node scripts/build.mjs            (also runs as `npm run build` and before `npm pack` / `npm publish`)
//
// dist/ gets:
//   - index.js, copied from src/index.js;
//   - the browser ES modules from web/ (piper_front, nano_piper_voice, nano_front, nano_dsp, tiny_voice), copied flat beside
//     index.js so their relative imports resolve inside the package. src/ only holds one-line re-exports of
//     ../../web/, which resolve inside the repo and nowhere else;
//   - the wasm runtime that SanoTTS.load() injects from assetBase, for self-hosting.
//
// The build fails if a source file is missing, if a copy does not match its source byte for byte, or if any
// module in dist/ imports a relative path that is not itself in dist/.

import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync } from 'node:fs';
import { dirname, join, normalize, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

const PKG = join(dirname(fileURLToPath(import.meta.url)), '..');
const WEB = join(PKG, '..', 'web');
const DIST = join(PKG, 'dist');

const MODULES = ['piper_front.js', 'nano_piper_voice.js', 'nano_front.js', 'nano_dsp.js', 'tiny_voice.js'];
const RUNTIME = [
  'snt_g2p.js', 'snt_g2p.wasm', 'snt_g2p.data',
  'snt_voice.js', 'snt_voice.wasm',
  'snt_nano_heart.js', 'snt_nano_heart.wasm',
  'snt_nano_heartnano.js', 'snt_nano_heartnano.wasm',
  'trellis_frontend.js',
  'snt_g2p_piper18.js', 'snt_g2p_piper18.wasm', 'snt_g2p_piper18.data',
];

const sha = (p) => createHash('sha256').update(readFileSync(p)).digest('hex');

function fail(msg) {
  console.error(`build failed: ${msg}`);
  process.exit(1);
}

const plan = [[join(PKG, 'src', 'index.js'), 'index.js'], ...[...MODULES, ...RUNTIME].map((f) => [join(WEB, f), f])];
for (const [src] of plan) if (!existsSync(src)) fail(`missing source ${relative(join(PKG, '..'), src)}`);

// src/<module>.js must still be the one-line re-export of the web module it stands for; anything else would mean
// the repo and the package run different code.
for (const f of MODULES) {
  const shim = join(PKG, 'src', f);
  if (!existsSync(shim)) continue;
  const text = readFileSync(shim, 'utf8').trim();
  const reexport = new RegExp(`^export (\\*|\\{[^}]*\\}) from '\\.\\./\\.\\./web/${f.replace('.', '\\.')}';$`);
  if (!reexport.test(text)) fail(`src/${f} is no longer a plain re-export of web/${f}`);
}

rmSync(DIST, { recursive: true, force: true });
mkdirSync(DIST, { recursive: true });
let bytes = 0;
for (const [src, name] of plan) {
  const dst = join(DIST, name);
  copyFileSync(src, dst);
  if (sha(dst) !== sha(src)) fail(`${name}: copy differs from ${src}`);
  bytes += statSync(dst).size;
}

// Every relative import / export-from / dynamic import in dist/*.js must land inside dist/.
const SPEC = /(?:\bimport\s*(?:[^'"()]*?\bfrom\s*)?|\bexport\s+[^'"]*?\bfrom\s*|\bimport\s*\(\s*)['"](\.{1,2}\/[^'"]+)['"]/g;
for (const name of readdirSync(DIST).filter((n) => n.endsWith('.js'))) {
  const text = readFileSync(join(DIST, name), 'utf8');
  for (const m of text.matchAll(SPEC)) {
    const target = normalize(join(DIST, m[1]));
    if (!target.startsWith(DIST + '/') || !existsSync(target)) fail(`dist/${name} imports ${m[1]}, which is not in dist/`);
  }
}

console.log(`built dist/: ${plan.length} files, ${(bytes / 1e6).toFixed(2)} MB`);
