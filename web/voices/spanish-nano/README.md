# Spanish nano voice (`spanish-nano`)

A 110,143-parameter Spanish voice at 24 kHz for the browser demo and the `sanotts-web` npm package. It uses the phoneme ids of the Piper voice `es_ES-davefx-medium` (espeak voice `es`). `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the decoder in `nano_dsp.js`.

## Files

| File | What it is | Bytes | SHA-256 |
|---|---|---:|---|
| `front_q8.bin` | int8 duration and acoustic front end | 99,216 | `6b42ea504266c549d5720d01260bb11f50d465db3ddcadd6d09db58fb93cd09f` |
| `dsp_decoder.npz` | float16 harmonic-plus-noise decoder | 104,164 | `e29cec1a4f5110e0fb3bfe5764f14ed477e76ee4fc5ab81e75b258ea80558066` |
| `nano_q8_meta.h` | front tensor offsets and shapes, read at load time | 6,374 | `94544dea918f2453947616dca571fb6d0782ab84643d325a9738435a7d0e7d8b` |
| `piper-phoneme-config.json` | phoneme ids, vowel clusters and espeak voice of the source Piper voice | 6,175 | `7d82d069eccca0f87963bd23c33166fe1ef6d24a6b231543931bfe692397f256` |
| `meta.json` | file names, sizes, sha256 and frontend settings | 792 | `b1e0e5113782373bb5e8b9f2d889dc450d14d7e5cf4cee3c85c3eb15f27a3483` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## Licence and attribution

Source voice data: davefx (https://github.com/OHF-Voice/voice-datasets), CC0. No attribution is required.

The code that runs the voice is GPL-3.0-or-later, like the rest of this repository.

## Checks

- JS against the Python `sanotts` package on the held-out sentences of the source voice's text set: phoneme ids exact on 357/358 (the one miss is a reference-manifest anomaly; piper-tts 1.8.0 run on that text gives the JS ids); durations identical on every row; audio within 3.3e-4 on three rows (`node tools/verify_nano_voice_node.mjs --voice spanish-nano`, fixture `tools/fixtures/spanish_nano_golden`).
- Whisper word error rate on 200 held-out sentences, plain / with symbols: 5.12% / 8.44%.

## Use

Serve this folder as `voices/spanish-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
