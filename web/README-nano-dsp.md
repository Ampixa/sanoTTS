# nano_dsp.js: harmonic-plus-noise decoder for nano voices (browser / Node)

`web/nano_dsp.js` is a dependency-free ES module that ports `pypkg/sanotts/nano_dsp.py` one-to-one. It turns
mel-100 frames into 24 kHz audio for voices whose `meta.json` names a `dsp_decoder` (for example
`web/voices/german-nano`). It keeps the Python function names and arithmetic order. Where Python computes in
float32, the port rounds with `Math.fround`; everywhere else it computes in float64. It has its own radix-2 real
FFT and an exact 64-bit splitmix64 built from 32-bit halves.

## API

```js
import { DspWeights, loadDspWeights, render, DspStream } from './nano_dsp.js';

const w = await loadDspWeights('voices/german-nano/dsp_decoder.npz'); // or DspWeights.load_npz(uint8Array)
const audio = render(w, mel, 7);          // mel: Float32Array [100, T] channel-major -> Float32Array (T-1)*256

const s = new DspStream(w, 7);            // streaming: chunks concatenate to render() (float32 rounding)
const a = s.push(melChunk /* [100, k] */, false);
const b = s.push(lastChunk, true);        // final push flushes the tail
```

- Weights: the voice's `.npz` file is parsed directly. It is a zip of `.npy` files, stored or deflated, holding
  float16, float32, float64 or int64 arrays, and zip64 headers are handled. Deflated members use
  `DecompressionStream('deflate-raw')`, which current browsers and Node 18+ provide. No build-time conversion
  is needed.
- Layouts: Python returns some arrays as `[n_bins, t]`. The JS port stores every per-frame array frame-major
  instead (`env`, noise spectra and `white()` are `[t, n_bins]`), and complex arrays are `{ re, im }`. Mel
  inputs keep numpy's `[100, T]` C order.
- Also exported, under their Python names: `controls`, `_Synth` (`frame_params`, `white`, `_white`, `tables`),
  `_OLA`, `_harm_from_tables`, `_band_interp_matrix`, `_minimum_phase`, `_minphase_matrix`,
  `_noise_interp_matrix`, `_mel_centres`, `_interp_bands`, `_gelu`, `_layernorm`, `_conv_valid`,
  `_pad_edges`, `_splitmix64` (BigInt in, BigInt out).
- `render_controls(w, h, seed)` and `ControlStream(w, seed).push(h, final)` are the synth alone, fed per-frame
  controls `h` (`{ data, rows }` or a flat frame-major `[T, 66]` array) instead of a mel; `render()` is the control
  network followed by `render_controls()`. `w` needs only the synth fields (`theta`, `minphase`, `mp_noclamp`,
  `harm_bands`, `noise_bands`, `noise_fft`). The tiny voices (`tiny_voice.js`) use them. Added 2026-12-13; the
  nano voices' output is bit-identical before and after (7 voices, synthesize, render and DspStream compared).
- `stream_local(frontW, dspW, null, ids, opts)` drives the nano front end (`nano_front.js`) into `DspStream`.
  Only the `prefix_ids === null` form is ported. That is the whole-text path the Piper-front voices use, one
  call per sentence.

## Verify

```sh
python3 tools/dump_nano_dsp_golden.py        # regenerate tools/fixtures/nano_dsp_golden (needs numpy, piper-tts)
node tools/verify_nano_dsp_node.mjs          # per-stage max |diff| vs Python, then the RTF benchmark; exit 1 on failure
node tools/verify_nano_dsp_node.mjs --no-bench
```

The verifier computes every stage end to end in JS, without feeding in golden intermediates, so each diff shows
the drift accumulated up to that stage. Results from 2026-11-28 (numpy 2.5.3, Node v26.4.0, Apple M3 Pro),
German nano weights:

| stage | max \|diff\| | bound |
|---|---|---|
| splitmix64, white noise (cached frames, complex64) | 0 (bit-identical) | exact |
| white noise past the 4096-frame cache (float64) | 4.4e-16 | 1e-14 |
| min-phase / band-interp matrices | 6e-17 / 0 | 1e-5 / 1e-6 |
| controls (head outputs), all cases | 6.8e-13 | 1e-4 |
| f0 / amp / env / th | 8.5e-14 / 0 / 1.2e-7 / 3.6e-6 | 1e-4 |
| harmonic tables | 6.5e-12 | 1e-4 |
| harmonic part / noise part (OLA) | 1.3e-7 / 3.7e-9 | 1e-3 |
| final audio (real German mel, peak 0.30) | 1.3e-7 | 1e-3 |
| DspStream, schedules 7/13/1/29, 1, 3/7, 4/16, 8/128, whole, vs Python render | 1.3e-7 | 1e-3 |
| DspStream push sizes vs Python | equal | exact |

The verifier also loads two extra deflated float32 weight sets made from random weights. They cover the
clamp-active FFT min-phase path and the theta-only path. Their audio matches Python to 1.2e-7 × peak
(bound 1e-6 × peak).

Known deviations, all within float32 rounding:

- `th` differs by up to 3.6e-6 rad. Python computes `bands @ mpm32` as a float32 BLAS matmul, while JS sums in
  float64 and rounds once.
- `env` differs by about one float32 ulp, from float32 `exp` and the matmul order.
- In the clamp path, numpy 2 runs float32 FFTs and the port runs float64 FFTs.
- The GELU erf table is built from a series in JS, not from libm `erf`. The difference is below 1e-15, against a
  table interpolation error of 2e-9.

## Speed (Node v26.4.0, Apple M3 Pro, one thread)

10 s of audio (938 frames, the real mel tiled), median of 7 runs:

| path | time | RTF |
|---|---|---|
| `render()` | 104 ms | 0.010 |
| `DspStream`, 32-frame pushes | 114 ms | 0.011 |
| `DspStream`, 4-frame pushes | 174 ms | 0.017 |

The first call takes about 20 ms longer because it builds the erf table and the matrices. On the same machine,
the Python `render()` takes 28 ms (RTF 0.0028) with its white-noise cache warm.

## End-to-end voice: text -> audio (German nano)

`web/nano_piper_voice.js` plays a nano voice that uses a Piper voice's phoneme ids. It mirrors `sanotts.engine` for
such a voice: Piper's sentences, then per sentence `nano_dsp.stream_local` with seed `DEFAULT_NANO_SEED`
(`2236265385529901705n`), a first chunk of 4 frames, chunks doubling to 128, and each piece clipped to [-1, 1].
The chain is:

- text -> Piper 1.8 ids: `snt_g2p_piper18` + `piper_front.js`
- ids -> mel-100: the int8 local-feature duration and acoustic front, `web/nano_front.js`, a port of the folded
  path in `nano.py`
- mel -> audio: `nano_dsp.js`

```js
import { loadPiperNanoVoice } from './nano_piper_voice.js';
const voice = await loadPiperNanoVoice({ meta, g2p /* SaanoG2PPiper18 instance */, readFile: (name) => bytesOf(name) });
for (const { samples } of voice.stream('Guten Morgen! Wie geht es dir?')) play(samples, voice.sampleRate);
```

The existing C/wasm nano runtime (`snt_nano_wasm.c`) cannot run this voice. Its shapes are fixed at compile
time, it has no `NANO_LOCAL_FEATURES` path, and it always decodes with the neural decoder (it requires
`dec_blob`). Porting the front end to JS was simpler than adding a mel-out mode to the C runtime: the front is
45k parameters with kernel 3.

Verify with `node tools/verify_nano_front_node.mjs`. The golden data is `tools/fixtures/nano_front_golden`,
made by `tools/dump_nano_front_golden.py` from the 382-row Piper 1.8 held-out manifest. Results from
2026-11-28 (Node v26.4.0, M3 Pro):

| check | result |
|---|---|
| text -> ids, all 382 held-out rows | 382/382 exact |
| durations, all 382 rows | 382/382 identical (0 tokens differ) |
| mel max \|diff\| (3 rows, 185/470/504 frames) | 7.6e-6 |
| audio max \|diff\|, JS stream vs Python engine stream | 8.5e-5 (peak 0.33) |
| JS whole render vs Python stream | 8.5e-5 |
| JS stream == JS whole render | 1.5e-8 |
| first piece size and piece count vs Python | equal |

The audio diff (8.5e-5) is larger than the decoder-only diff (1.3e-7). It comes from the mel: numpy's float32
sgemm sums in a different order than the JS port, which accumulates in float64 and rounds once. The resulting
float32-level mel differences move f0, and the phase drift accumulates over the utterance.

Speed, from text to audio, for 11.4 s of audio in 3 sentences (median of 7 runs):

| measure | value |
|---|---|
| time to first audio (text -> first 768 samples) | 3.8 ms |
| whole text | 246 ms (RTF 0.021) |
| cold load (g2p module + espeak data + weights, Node) | 29 ms |

Browser check: run `node tools/browser_smoke_nano.mjs [--regress german,heartnano]`. It drives headless Chrome
over the DevTools protocol. On `index.html?voices=local`, "Hallo! Ich bin eine winzige Stimme in deinem
Browser." gives:

- 3.27 s of audio, rms 0.054, peak 0.33;
- 9 WebAudio buffers, the first scheduled 0.15-0.18 s after the click (including the download);
- compute about 34x faster than real time;
- audio bit-identical to Node.

With the default host order (Hugging Face, then GitHub, then this site), the voice still plays but takes
1.45 s, because Hugging Face and GitHub do not host `german-nano` yet.

## More languages (2026-11-30)

The same runtime plays `french-nano`, `spanish-nano`, `italian-nano`, `vietnamese-nano`, `russian-nano` and
`hindi-nano`. Each is a voice folder and nothing else; no code is language-specific. Check any of them with
`node tools/verify_nano_voice_node.mjs --voice <key>`, which reads `tools/fixtures/<key with _>_golden`
(every held-out row's ids and durations, plus mel and audio for three rows). Results are in each voice's
`README.md`: ids exact on every held-out row except one Spanish manifest anomaly and four Hindi rows with
Devanagari digits after a hyphen; durations identical on every row; audio max |diff| at most 3.3e-4.
