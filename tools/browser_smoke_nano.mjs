#!/usr/bin/env node
// Headless-Chrome smoke test of web/index.html with a meta.json-driven voice (nano or tiny; default german-nano):
// serves web/ with `python3 -m http.server`, drives Chrome over the DevTools protocol (no npm dependencies; Node
// >= 22 for the global WebSocket), selects the voice, presses Synthesize, and checks that audio was produced
// and scheduled on WebAudio. It then renders the same text in Node with web/nano_piper_voice.js (nano voices) or
// web/tiny_voice.js (meta.json runtime "tiny", e.g. en-hfc-26k) and compares.
//
//   node tools/browser_smoke_nano.mjs [--voice german-nano] [--hosts local|default] [--chrome PATH]
//                                     [--regress german,heartnano]   (also synthesize these existing voices)
//
// Exits 1 on failure. Uses a throwaway Chrome profile under the OS temp dir and removes it afterwards.

import { spawn } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const KEY = opt('--voice', 'german-nano');
const HOSTS = opt('--hosts', 'local');
const REGRESS = opt('--regress', '').split(',').filter(Boolean);
const CHROME = opt('--chrome', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome');
const PORT = 8000 + Math.floor(Math.random() * 1000);
const DBG = PORT + 1000;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const server = spawn('python3', ['-m', 'http.server', String(PORT), '--bind', '127.0.0.1'], { cwd: join(ROOT, 'web'), stdio: 'ignore' });
const profile = mkdtempSync(join(tmpdir(), 'sanotts-smoke-'));
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${DBG}`, `--user-data-dir=${profile}`,
  '--autoplay-policy=no-user-gesture-required', '--no-first-run', '--no-default-browser-check', 'about:blank'],
{ stdio: 'ignore' });

let failed = false;
const check = (name, ok, detail) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? ': ' + detail : ''}`); if (!ok) failed = true; };

async function cdpTarget() {
  for (let i = 0; i < 100; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${DBG}/json/list`)).json();
      const page = list.find((t) => t.type === 'page');
      if (page) return page.webSocketDebuggerUrl;
    } catch { /* Chrome still starting */ }
    await sleep(100);
  }
  throw new Error('Chrome DevTools endpoint did not come up');
}

try {
  const ws = new WebSocket(await cdpTarget());
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = () => rej(new Error('CDP websocket failed')); });
  let id = 0;
  const pending = new Map(), consoleLines = [];
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
    if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') {
      consoleLines.push(msg.params.args.map((a) => a.value ?? a.description).join(' '));
    }
    if (msg.method === 'Runtime.exceptionThrown') consoleLines.push('exception: ' + msg.params.exceptionDetails.text);
  };
  const send = (method, params = {}) => new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
  const evaluate = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.result.exceptionDetails) throw new Error(`page: ${r.result.exceptionDetails.exception?.description || r.result.exceptionDetails.text}`);
    return r.result.result.value;
  };
  await send('Runtime.enable');
  await send('Page.enable');
  const url = `http://127.0.0.1:${PORT}/index.html${HOSTS === 'local' ? '?voices=local' : ''}`;
  await send('Page.navigate', { url });
  let state = '';
  for (let i = 0; i < 300 && !/ready|failed/.test(state); i++) { await sleep(100); state = await evaluate('document.getElementById("state") ? document.getElementById("state").textContent : ""').catch(() => ''); }
  check('page runtime ready', state.includes('ready'), state);

  // Count what reaches WebAudio: wrap AudioBufferSourceNode.start
  await evaluate(`(() => { window.__sched = []; const o = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function(when) { window.__sched.push({when, len: this.buffer.length, t: performance.now()}); return o.apply(this, arguments); }; })()`);
  const t0 = Date.now();
  const text = await evaluate(`(async () => { const v = VOICES.find(x => x.key === ${JSON.stringify(KEY)});
    if (!v) throw new Error('no voice ${KEY}'); selectVoice(v); window.__t0 = performance.now(); await synth();
    return document.getElementById('text').value; })()`);
  const res = await evaluate(`(() => { const p = lastPcm; let ss = 0, pk = 0; for (const v of p) { ss += v*v; pk = Math.max(pk, Math.abs(v)); }
    return { n: p.length, sr: lastSr, rms: Math.sqrt(ss / p.length), peak: pk, state: document.getElementById('state').textContent,
      time: document.getElementById('time').textContent, rtf: document.getElementById('rtf').textContent,
      log: document.getElementById('log').textContent, sched: window.__sched.length,
      schedSamples: window.__sched.reduce((a, s) => a + s.len, 0), firstSchedMs: window.__sched.length ? window.__sched[0].t - window.__t0 : null,
      ctx: audioCtx && audioCtx.state, pcm: Array.from(p) }; })()`);
  console.log(`page: ${res.state} | ${res.time} | ${res.rtf}`);
  console.log(res.log.trim().split('\n').map((l) => '  log: ' + l).join('\n'));
  const secs = res.n / res.sr;
  check('synthesis finished', /^done/.test(res.state), res.state);
  check('audio length sane', secs > 1 && secs < 30, `${secs.toFixed(2)} s at ${res.sr} Hz for ${JSON.stringify(text)}`);
  check('audio level sane', res.rms > 0.01 && res.rms < 0.3 && res.peak <= 1, `rms ${res.rms.toFixed(4)}, peak ${res.peak.toFixed(3)}`);
  check('pieces scheduled on WebAudio', res.sched > 1 && res.schedSamples === res.n,
    `${res.sched} buffers, ${res.schedSamples} samples, first after ${res.firstSchedMs?.toFixed(0)} ms (incl. download), context ${res.ctx}`);
  check('no console errors', consoleLines.length === 0, consoleLines.slice(0, 5).join(' | '));

  { // a click on the language's tile picks this voice (the tile's default size); a notDefault voice is a size
    // chip of its tile instead: the tile click keeps the default, and the chip picks this voice
    const picked = await evaluate(`(() => { const v = VOICES.find(x => x.key === ${JSON.stringify(KEY)});
      selectVoice(VOICES.find(x => x.key === 'amy'));
      const g = v.group || v.key;
      const head = VOICES.filter(x => (x.group || x.key) === g && !x.notDefault)
        .sort((a, b) => paramCount(a) - paramCount(b))[0] || v;
      const tileOf = () => [...document.querySelectorAll('#mascots .m')].find(t => t.querySelector('.name') &&
        t.querySelector('.name').textContent === head.flag + ' ' + head.label);
      if (!tileOf()) return 'no tile named ' + head.label;
      tileOf().querySelector('.art').click();
      if (!v.notDefault) return voice.key;
      if (voice.key !== head.key) return 'tile click picked ' + voice.key + ', not its default ' + head.key;
      const chip = [...tileOf().querySelectorAll('.chip')].find(c => c.textContent === v.params);
      if (!chip) return 'no ' + v.params + ' size chip on the ' + head.label + ' tile';
      chip.click();
      return voice.key; })()`);
    check('tile click picks this voice', picked === KEY, `picked ${picked}`);
  }
  { // the Sample-column button of this voice
    const note = await evaluate(`(async () => { const b = document.querySelector('button.samp[data-voice=${JSON.stringify(KEY)}]');
      if (!b) return 'no sample button'; await playSample(b); return b.parentElement.querySelector('.sampnote').textContent; })()`);
    check('sample button plays', /s of audio in/.test(note), note);
  }
  for (const k of REGRESS) { // the voices that were there before still play
    const r = await evaluate(`(async () => { selectVoice(VOICES.find(x => x.key === ${JSON.stringify(k)})); await synth();
      const p = lastPcm; let ss = 0; for (const v of p) ss += v*v;
      return { state: document.getElementById('state').textContent, n: p.length, sr: lastSr, rms: Math.sqrt(ss / p.length) }; })()`);
    check(`regression: ${k} plays`, /^done/.test(r.state) && r.n > r.sr && r.rms > 0.005,
      `${r.state} ${(r.n / r.sr).toFixed(2)} s rms ${r.rms.toFixed(4)}`);
  }
  check('no console errors after regression voices', consoleLines.length === 0, consoleLines.slice(0, 5).join(' | '));

  // Same text in Node through the same modules
  const { default: SaanoG2PPiper18 } = await import(pathToFileURL(join(ROOT, 'web/snt_g2p_piper18.js')));
  const { loadPiperNanoVoice } = await import('../web/nano_piper_voice.js');
  const { isTinyMeta, loadTinyVoice } = await import('../web/tiny_voice.js');
  const g2p = await SaanoG2PPiper18({ locateFile: (n) => join(ROOT, 'web', n), print: () => {}, printErr: () => {} });
  const vdir = join(ROOT, 'web/voices', KEY);
  const meta = JSON.parse(readFileSync(join(vdir, 'meta.json'), 'utf8'));
  const readFile = async (n) => new Uint8Array(readFileSync(join(vdir, n)));
  const v = isTinyMeta(meta) ? await loadTinyVoice({ meta, g2p, readFile }) : await loadPiperNanoVoice({ meta, g2p, readFile });
  const node = v.synthesize(text).samples;
  let d = node.length === res.pcm.length ? 0 : Infinity;
  if (d === 0) for (let i = 0; i < node.length; i++) d = Math.max(d, Math.abs(node[i] - res.pcm[i]));
  check('browser audio == Node audio', d < 1e-6, `max |diff| ${d}`);
  console.log(`wall ${((Date.now() - t0) / 1000).toFixed(1)} s`);
  ws.close();
} catch (e) {
  check('smoke run', false, e && e.message ? e.message : String(e));
} finally {
  chrome.kill();
  server.kill();
  await sleep(300);
  rmSync(profile, { recursive: true, force: true });
}
process.exit(failed ? 1 : 0);
