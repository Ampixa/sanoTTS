# sanotts-web

Browser-native neural text-to-speech — WebAssembly, no server, no API key.
This package wraps the same runtime that powers the live demo at
[ampixa.com/sanotts](https://ampixa.com/sanotts/): an espeak-ng
phonemizer compiled to wasm, feeding a tiny duration/acoustic/decoder stack,
also compiled to wasm.

Several model families ship, and `synthesize()` picks the right runtime from the
voice's own `meta.json` — nothing to configure:

| Voice | Params | Rate | Runtime |
|---|---:|---:|---|
| `heartnano` | 294,279 | 24 kHz | `snt_nano` |
| `heart` | 2,272,145 | 24 kHz | `snt_nano` |
| `german-nano`, `french-nano`, … | 109k–110k | 24 kHz | nano (JavaScript) |
| `en-hfc-26k` | 26,435 | 24 kHz | tiny (JavaScript) |
| `amy`, `kristin`, `hfc`, … | 0.75M–1.8M | 22.05 kHz | piperlite |

Measured in headless Chromium on an M-series Mac, `heartnano` renders 4.2 s of
speech in **51 ms** — roughly 80× faster than real time.

Zero runtime dependencies. `dist/` ships the wasm runtime (~4.4 MB, plus 11.6 MB of espeak data for the nano and
tiny voices' Piper 1.8 phonemizer), built by `npm run build`; voice
weights are fetched lazily at runtime (see [Voices](#voices) below).

## Install

```
npm install sanotts-web
```

> Published on npm as [`sanotts-web`](https://www.npmjs.com/package/sanotts-web).
> See [Deploy on your own site](#deploy-on-your-own-site) for a no-install way
> to use it too.

## Usage

```js
import { SanoTTS, playAudio } from 'sanotts-web';

const tts = await SanoTTS.load();               // defaults to the hosted demo's assets
const result = await tts.synthesize('Hello! I am a tiny voice living in your browser.', {
  voice: 'heartnano',   // 294k parameters, 24 kHz
});

console.log(result.samples.length, result.sampleRate); // Float32Array, 22050
playAudio(result);
```

`synthesize()` resolves to:

```ts
{
  samples: Float32Array,   // mono PCM, range [-1, 1]
  sampleRate: number,      // 22050 for every current voice
  phonemeCount: number,    // length of the id sequence the phonemizer produced
  elapsedMs: number,       // wall-clock time spent in the wasm synth call
}
```

### API

- **`SanoTTS.load({ assetBase })`** — loads the G2P + acoustic/decoder wasm
  modules. Call once. `assetBase` defaults to the hosted demo
  (`https://ampixa.github.io/sanoTTS/`); point it at your own host to
  self-host the wasm runtime (see below).
- **`tts.synthesize(text, { voice, voiceBase, lengthScale, maxSeconds })`** —
  phonemizes `text` and renders audio with the given voice. `voiceBase`
  defaults to Hugging Face (see [Voices](#voices)); `lengthScale` overrides
  the voice's default speaking rate (larger is slower; 1 is the `snt_nano`
  voices' own pace); `maxSeconds` caps the output buffer (default 20s).
  `lengthScale` applies to every voice, including the `snt_nano` voices
  (`heart`, `heartnano`), when the hosted `snt_nano_*` wasm modules export
  `snt_nano_wasm_set_length_scale`; a module built without it ignores the
  option.
- **`tts.loadVoice(key, { voiceBase })`** — fetch + cache a voice's weight
  bundle ahead of time (e.g. while the user is still choosing a voice), so
  the first `synthesize()` call for that voice doesn't pay the network
  round-trip.
- **`playAudio(result, { audioContext })`** — plays a `synthesize()` result
  through WebAudio. Pass an existing `AudioContext` to reuse it instead of
  creating (and leaking) a new one per call.
- **`KNOWN_VOICES`** — a small static array (`{ key, label, language, flag }`)
  for building a voice picker UI. Not authoritative for synthesis — the
  actual espeak voice code, phoneme-table slot, and length scale used at
  synthesis time always come from that voice's own `meta.json`, fetched
  lazily by `loadVoice()`/`synthesize()`.
- **`DEFAULT_ASSET_BASE`** — the hosted-demo URL used as the default for
  both `assetBase` and `voiceBase`.
- **`synthesizeStream(tts, text, opts)`** — an async generator of
  `{ samples, sampleRate, sentence, sentences }` pieces (nano and tiny voices
  stream; other voices yield one piece).
- **`loadTinyVoice({ meta, readFile, g2p })`**, **`loadTinyVoiceFromUrl(base, { g2p })`**,
  **`isTinyMeta(meta)`**, **`TinyFormatError`** — the tiny voice runtime on its
  own, without `SanoTTS` (see [Tiny voice](#tiny-voice-english)).

This package is browser-only: it loads the Emscripten wasm glue by injecting
`<script>` tags (the glue files are UMD builds, not ES modules, so
`import`-ing them directly would trap their exports in module-private
scope). It will throw if `document` is unavailable (e.g. under plain Node).

## Voices

| Key | Language | espeak voice | notes |
|---|---|---|---|
| `amy` | English | `en-us` | 1.46M params, SCOREQ 4.13 |
| `kristin` | English | `en` | 1.40M params, SCOREQ 4.09 |
| `hfc` | English | `en-us` | 1.83M params, SCOREQ 3.94 |
| `vietnamese` | Vietnamese | `vi` | 1.46M params |
| `indonesian` | Indonesian | `id` | 1.46M params |
| `nepali` | Nepali | `ne` | 1.47M params |
| `hindi` | Hindi | `hi` | 1.50M params |
| `chinese` | Mandarin | `cmn` | 1.50M params |

Each voice is `meta.json` (params, ~1KB) + `front_*.bin` (duration +
acoustic) + `dec_*.bin` or `model_*.bin` (decoder) — 0.3 to 8.7 MB per voice depending on precision,
8.7 MB for `heart`, and 337 KB for the int8 `heartnano`.

These are **not** bundled in this package. They are fetched the first time a
voice is used, then cached in memory for the life of the page. `voiceBase`
defaults to
[huggingface.co/ampixa/sanoTTS](https://huggingface.co/ampixa/sanoTTS), which
is built to serve model weights and sends the CORS headers a browser needs;
if it cannot be reached, the package falls back to the Pages host. Passing
`voiceBase` yourself turns that fallback off, so a self-hosted deployment
never quietly reaches back to our servers.

The wasm modules are a separate question and still come from `assetBase`.
They are injected as `<script>` tags, which is fussy about MIME types, so
they stay on the Pages host unless you self-host them.

### Nano voices (twelve voices across ten languages)

Twelve voices of 109k–110k parameters at 24 kHz ship as pure-JavaScript nano voices: `amy-nano`, `hfc-nano`,
`kristin-nano`, `german-nano`, `french-nano`, `spanish-nano`, `italian-nano`, `vietnamese-nano`, `russian-nano`,
`hindi-nano`, `indonesian-nano`, and `nepali-nano`. `synthesize()` recognises them from their `meta.json`, where
`frontend.type` is `"piper-espeak"` and a `dsp_decoder` is named, and routes them to the JS runtime automatically:

1. Piper 1.8 phoneme ids come from `snt_g2p_piper18.{js,wasm,data}`. This is a separate espeak-ng build with
   11.6 MB of data, injected from `assetBase` the first time such a voice is used.
2. An int8 duration + acoustic front end (`nano_front.js`) turns the ids into mel frames.
3. A harmonic-plus-noise decoder (`nano_dsp.js`) turns the mel frames into audio.

Each voice is `meta.json`, `front_q8.bin` (96–99 KB), `nano_q8_meta.h`, `dsp_decoder.npz` (104 KB) and
`piper-phoneme-config.json`, about 215 KB in all. Sizes and sha256 values are checked against `meta.json`.

```js
import { SanoTTS, synthesizeStream } from 'sanotts-web';
const tts = await SanoTTS.load();
for await (const piece of synthesizeStream(tts, 'Guten Morgen! Wie geht es dir?', { voice: 'german-nano' })) {
  // piece.samples: Float32Array at piece.sampleRate (24000); the first piece is 768 samples
}
```

| Voice | Language | Params | WER plain / symbols (200 held-out) | UTMOS plain |
|---|---|---:|---|---:|
| `hfc-nano` | English (HFC) | 110,143 | 3.89% / 4.03% | 4.19 |
| `amy-nano` | English (Amy) | 110,143 | 4.06% plain | 4.04 |
| `kristin-nano` | English (Kristin) | 109,630 | 4.57% / 5.14% | 4.12 |
| `german-nano` | German | 110,143 | 8.33% / 11.41% | – |
| `french-nano` | French | 110,143 | 7.13% / 10.54% | 2.74 |
| `spanish-nano` | Spanish | 110,143 | 5.12% / 8.44% | 2.18 |
| `italian-nano` | Italian | 110,143 | 4.95% / 6.69% | 2.91 |
| `indonesian-nano` | Indonesian | 109,858 | 8.27% / 10.79% | 2.18 |
| `vietnamese-nano` | Vietnamese | 110,143 | 17.61% / 13.77% | 1.96 |
| `russian-nano` | Russian | 109,288 | 10.35% / 9.15% | 2.96 |
| `hindi-nano` | Hindi | 109,630 | 10.73% / 14.43% | 3.27 |
| `nepali-nano` | Nepali | 110,143 | – | 2.10 |

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

`npm test` builds `dist/` and checks all twelve nano voices end-to-end through the built package (plus exact
numerical parity against the Python package wherever golden fixtures are present).

### Tiny voice (English)

`en-hfc-26k` is an English voice of **26,435 weights: 53 KB** of float16 (`tiny_f16.bin`, 53,254 bytes), 24 kHz,
espeak voice `en-us`. `synthesize()` recognises it from its `meta.json` (`"runtime": "tiny"`) and plays it in
JavaScript (`tiny_voice.js`): the same Piper 1.8 ids as the nano voices go into one small network that predicts each
phoneme's duration and, for every 256-sample frame, the 66 controls of the same harmonic-plus-noise synth
(`nano_dsp.js`). There is no mel spectrogram and no neural decoder; besides the weights the synth stores 80 phase
constants.

```js
const r = await tts.synthesize('Hello! I am a tiny voice living in your browser.', { voice: 'en-hfc-26k' });
```

What to expect:

- **The text front is far bigger than the voice.** The voice folder is 60 KB (`tiny_f16.bin`, `meta.json`,
  `piper-phoneme-config.json`), but it needs the Piper 1.8 espeak build `snt_g2p_piper18.{js,wasm,data}`:
  11,978,299 bytes (11.55 MB of data, 332 KB of wasm, 94 KB of JS), 6.5 MB gzipped. That is about 225 times the
  voice. It is shared with the nano voices and fetched once.
- **Quality:** predicted MOS 3.68, against 4.19 for the 110k-parameter English nano voice. Pick it for size, not
  sound.
- **Speed:** in Node 26 on an M-series Mac, 7.9 s of audio renders in 46 ms (real-time factor 0.006); the first
  streamed piece (768 samples) is ready 8.6 ms after the call.
- **Commercial use:** for commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).
- **Integrity:** the blob's size and sha256 are checked against `meta.json` on every origin (WebCrypto, or a
  built-in SHA-256 where WebCrypto is unavailable, e.g. plain `http://` pages), and its header is validated
  strictly; a mismatch throws instead of playing.

Without `SanoTTS`, the voice can be loaded directly; `g2p` is an instantiated `snt_g2p_piper18` module (leave it out
to speak phoneme ids only):

```js
import { loadTinyVoiceFromUrl } from 'sanotts-web';
const voice = await loadTinyVoiceFromUrl('https://huggingface.co/ampixa/sanoTTS/resolve/main/web/voices/en-hfc-26k/', { g2p });
const { samples, sampleRate } = voice.synthesize('Hello there.');   // Float32Array at 24000 Hz
const pcm = voice.synthesizeIds(voice.sentences('Hello there.')[0], { lengthScale: 1.2 });   // Piper ids, BOS ... EOS
for (const { samples } of voice.stream('Hello there. How are you?')) { /* play each piece */ }
```

`npm test` also checks this voice against the numpy reference runtime on 8 sentences (durations identical, audio
correlation 1.0, max |diff| 9e-8), the streamed pieces against the whole render, text -> ids against Piper 1.8.0 on
388 held-out English sentences (all exact), and that malformed blobs, a wrong sha256 and out-of-range ids are refused.

## Deploy on your own site

### Option A — npm install

```js
import { SanoTTS, playAudio } from 'sanotts-web';

const tts = await SanoTTS.load({
  assetBase: 'https://your-cdn.example.com/sanotts/',   // where you copied dist/
});
const result = await tts.synthesize('Hello from my own server.', {
  voice: 'amy',
  voiceBase: 'https://your-cdn.example.com/sanotts/',   // where you copied voices/
});
playAudio(result);
```

Copy this package's `dist/` (the wasm runtime and JS modules: ~16 MB, of which
11.6 MB is the Piper 1.8 espeak data only the nano and tiny voices need) and the `voices/` directory from
[the sanoTTS repo](https://github.com/Ampixa/sanoTTS) (or scrape it from the
live Pages site) to your own static host, and point `assetBase`/`voiceBase`
at it.

### Option B — no build step, no npm

Skip the package entirely: copy `snt_g2p.js`, `snt_g2p.wasm`, `snt_g2p.data`,
`snt_voice.js`, `snt_voice.wasm`, and the `voices/` directory from
`web/` in the sanoTTS repo (or from `ampixa.github.io/sanoTTS`) onto your
static host, then load them exactly as `web/index.html` does:

```html
<script src="/sanotts/snt_g2p.js"></script>
<script src="/sanotts/snt_voice.js"></script>
<script type="module">
  const [G2P, Voice] = await Promise.all([SaanoG2P(), SaanoVoice()]);
  G2P._snt_g2p_init();
  // ...set voice, phonemize, synthesize — see web/index.html for the full sequence.
</script>
```

Either way, sizes to plan around:

- wasm runtime: ~700 KB total (espeak-ng G2P: ~2.5 MB uncompressed / ~700 KB
  gzipped including its phoneme-table data; acoustic/decoder wasm: ~40 KB)
- per-voice weights, fetched lazily on first use: **337 KB** int8
  (heart-nano), **~3 MB** f16 (the ten languages added 2026-09-08, widened
  to f32 after download), **5.5–8.7 MB** f32 (the older voices)
  yet shipped)

### CSP note

The wasm runtime needs `'wasm-unsafe-eval'` (or `'unsafe-eval'` on older
browsers that don't support the narrower directive) in your `script-src`
Content-Security-Policy — required for `WebAssembly.instantiate`/
`instantiateStreaming`. No other relaxations are needed; the runtime does
not `eval()` JavaScript.

## License

GPL-3.0. Builds on [piper](https://github.com/OHF-Voice/piper1-gpl) and
[espeak-ng](https://github.com/espeak-ng/espeak-ng) (both GPLv3). Full
pipeline: [github.com/Ampixa/sanoTTS](https://github.com/Ampixa/sanoTTS).
