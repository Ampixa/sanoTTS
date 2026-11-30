# Russian nano voice (`russian-nano`)

A 109,288-parameter Russian voice at 24 kHz for the browser demo and the `sanotts-web` npm package. It uses the phoneme ids of the Piper voice `ru_RU-irina-medium` (espeak voice `ru`). `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the decoder in `nano_dsp.js`.

## Files

| File | What it is | Bytes | SHA-256 |
|---|---|---:|---|
| `front_q8.bin` | int8 duration and acoustic front end | 95,808 | `db840995bd2f0349e94e3040d7413d154e848c212aded0226418d9c5164f0ad5` |
| `dsp_decoder.npz` | float16 harmonic-plus-noise decoder | 104,164 | `bc9c1e0c6b60fc2f6cc0870bdd4261c8133830d3764ed549b3d6391a953e3b1a` |
| `nano_q8_meta.h` | front tensor offsets and shapes, read at load time | 6,374 | `9dcd76a3072d3d3cae166a9b3b470831bdf6a328da32e7ac63a08d8db53823cf` |
| `piper-phoneme-config.json` | phoneme ids, vowel clusters and espeak voice of the source Piper voice | 4,765 | `c2ec28bb38e2b59e93b959b3e40348c1afebbd272f30fed5d41205d08e98a9d7` |
| `meta.json` | file names, sizes, sha256 and frontend settings | 792 | `f9edbd86235751901e706c6106fb0d83b27d089e35ea1fd8812dac8b32637da2` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## Licence and attribution

Source voice data: irina, from RHVoice (https://github.com/RHVoice/RHVoice). The source Piper voice gives no licence ("Unknown"). Check the terms before redistributing.

The code that runs the voice is GPL-3.0-or-later, like the rest of this repository.

## Checks

- JS against the Python `sanotts` package on the held-out sentences of the source voice's text set: phoneme ids exact on 363/363; durations identical on every row; audio within 3.3e-4 on three rows (`node tools/verify_nano_voice_node.mjs --voice russian-nano`, fixture `tools/fixtures/russian_nano_golden`).
- Whisper word error rate on 200 held-out sentences, plain / with symbols: 10.35% / 9.15%.

## Use

Serve this folder as `voices/russian-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
