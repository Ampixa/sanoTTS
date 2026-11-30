#!/usr/bin/env node
// Compare browser G2P ids with Piper 1.8 render18-held manifests.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
const moduleUrl = process.env.SAANOTTS_G2P_MODULE
  ? pathToFileURL(path.resolve(process.env.SAANOTTS_G2P_MODULE))
  : new URL('../web/snt_g2p.js', import.meta.url);
const { default: SaanoG2P } = await import(moduleUrl);
import { createPiperFrontend } from '../web/piper_front.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const [manifestPath, configPath] = process.argv.slice(2);
if (!manifestPath || !configPath) throw new Error('usage: node tools/verify_german_piper_front.mjs MANIFEST.jsonl CONFIG.json');
const rows = fs.readFileSync(manifestPath, 'utf8').trim().split('\n').map(JSON.parse);
const config = JSON.parse(fs.readFileSync(configPath, 'utf8'));
const wasm = await SaanoG2P({ locateFile: (name) => path.join(root, 'web', name) });
const setVoice = wasm.cwrap('snt_g2p_set_voice', 'number', ['string', 'number']);
const slot = Number(process.env.SAANOTTS_G2P_VOICE_SLOT ?? 0);
if (setVoice(config.espeak.voice, slot) !== 0) throw new Error(`could not select ${config.espeak.voice} espeak voice`);
const front = createPiperFrontend({ module: wasm, config });
let matches = 0;
const mismatches = [];
for (const row of rows) {
  const got = front.sentences(row.text).flat();
  const want = row.phoneme_ids.filter((id) => id !== 0);
  if (got.length === want.length && got.every((id, i) => id === want[i])) matches++;
  else mismatches.push({ id: row.id, text: row.text, got, want, phonemes: row.phonemes });
}
console.log(`exact: ${matches}/${rows.length}`);
console.log(`mismatches: ${mismatches.length}`);
for (const m of mismatches.slice(0, 25)) {
  const punct = /[,;:!?“”„"'()\-]/u.test(m.text) ? 'punctuation' : 'no punctuation';
  const decomposable = /[äöüÄÖÜßéèáà]/u.test(m.text) ? 'unicode/NFD candidate' : 'ASCII text';
  console.log(`${m.id} [${punct}; ${decomposable}] ${JSON.stringify(m.text)}`);
  console.log(`  got ${m.got.length}: ${m.got.join(',')}`);
  console.log(`  ref ${m.want.length}: ${m.want.join(',')}`);
  console.log(`  ipa ${m.phonemes}`);
}
front.dispose();
process.exitCode = mismatches.length ? 1 : 0;
