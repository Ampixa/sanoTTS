# French nano voice (`french-nano`)

A 110,143-parameter French voice at 24 kHz for the browser demo and the `sanotts-web` npm package. It uses the phoneme ids of the Piper voice `fr_FR-siwis-medium` (espeak voice `fr`). `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the decoder in `nano_dsp.js`.

## Files

| File | What it is | Bytes | SHA-256 |
|---|---|---:|---|
| `front_q8.bin` | int8 duration and acoustic front end | 99,216 | `22d2022df970b8ce031e3a8a163bd924db48b5bbc515bd48c5b1785a7a5b2a58` |
| `dsp_decoder.npz` | float16 harmonic-plus-noise decoder | 104,164 | `0179c3a33b96c95157189e11882cdc38d2f77effeed684efaa24cdd4b68320f1` |
| `nano_q8_meta.h` | front tensor offsets and shapes, read at load time | 6,374 | `95b67d619e311b1528b732b5b3868331e13e64bf784cf5c2122e8eca8f1c0f98` |
| `piper-phoneme-config.json` | phoneme ids, vowel clusters and espeak voice of the source Piper voice | 6,369 | `3b3efdbcdcae930c40d8255527170ec5c87bf05e510b67f53d75fd028df40f43` |
| `meta.json` | file names, sizes, sha256 and frontend settings | 791 | `c7b7591fceac2e461c134cc0974f7b7f8e6170e0e81483c3befbc3714ffcb122` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## Licence and attribution

Source voice data: "The SIWIS French Speech Synthesis Database, 2016" by Junichi Yamagishi, Pierre-Edouard Honnet, Philip N. Garner and Alexandros Lazaridis, University of Edinburgh, Centre for Speech Technology Research, https://doi.org/10.7488/ds/1705. Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). **Attribution required** wherever this voice is offered or redistributed.

The code that runs the voice is GPL-3.0-or-later, like the rest of this repository.

## Checks

- JS against the Python `sanotts` package on the held-out sentences of the source voice's text set: phoneme ids exact on 392/392; durations identical on every row; audio within 3.3e-4 on three rows (`node tools/verify_nano_voice_node.mjs --voice french-nano`, fixture `tools/fixtures/french_nano_golden`).
- Whisper word error rate on 200 held-out sentences, plain / with symbols: 7.13% / 10.54%.

## Use

Serve this folder as `voices/french-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
