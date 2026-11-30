# Vietnamese nano voice (`vietnamese-nano`)

A 110,143-parameter Vietnamese voice at 24 kHz for the browser demo and the `sanotts-web` npm package. It uses the phoneme ids of the Piper voice `vi_VN-vais1000-medium` (espeak voice `vi`). `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the decoder in `nano_dsp.js`.

## Files

| File | What it is | Bytes | SHA-256 |
|---|---|---:|---|
| `front_q8.bin` | int8 duration and acoustic front end | 99,216 | `7fe3833a3e96ca2fa4d6e9b7b12b7903b9f703c9fba61f69eac90bf0d3f68bab` |
| `dsp_decoder.npz` | float16 harmonic-plus-noise decoder | 104,164 | `f8168bebe6b0d59796a4bae73c9d15d28cff2d4b8d2088a5da89fc5c90243f04` |
| `nano_q8_meta.h` | front tensor offsets and shapes, read at load time | 6,375 | `1b6a589d384ee5e93950097cd04a243fb23c6fc43d0f628623db0d5c14fc6d4d` |
| `piper-phoneme-config.json` | phoneme ids, vowel clusters and espeak voice of the source Piper voice | 6,197 | `19240ab1eb13e5eb9c7dd00f9d1de5db08ff88d591c5008cbd24f1a25f51e13a` |
| `meta.json` | file names, sizes, sha256 and frontend settings | 795 | `f7a8a4f68991a56ecabf8fe688a105f09801450d2c9d6c6d5df6a75c55a406db` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## Licence and attribution

Source voice data: VAIS-1000 Vietnamese speech synthesis corpus and its contributors (https://ieee-dataport.org/documents/vais-1000-vietnamese-speech-synthesis-corpus). Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). **Attribution required** wherever this voice is offered or redistributed.

The code that runs the voice is GPL-3.0-or-later, like the rest of this repository.

## Checks

- JS against the Python `sanotts` package on the held-out sentences of the source voice's text set: phoneme ids exact on 390/390; durations identical on every row; audio within 3.3e-4 on three rows (`node tools/verify_nano_voice_node.mjs --voice vietnamese-nano`, fixture `tools/fixtures/vietnamese_nano_golden`).
- Whisper word error rate on 200 held-out sentences, plain / with symbols: 17.61% / 13.77%.

## Use

Serve this folder as `voices/vietnamese-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
