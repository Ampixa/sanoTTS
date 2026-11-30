# German nano voice (`german-nano`)

A 110,143-parameter German voice at 24 kHz for the browser demo and the `sanotts-web` npm package. It uses the phoneme ids of the Piper voice `de_DE-thorsten-medium` (espeak voice `de`). `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the decoder in `nano_dsp.js`.

## Files

| File | What it is | Bytes | SHA-256 |
|---|---|---:|---|
| `front_q8.bin` | int8 duration and acoustic front end | 99,216 | `33a0ef1676b94cc4a75f0f129058d16767378dc977d82642e23c1b145b8f0d48` |
| `dsp_decoder.npz` | float16 harmonic-plus-noise decoder | 104,164 | `0952a981910f7da26a3af93d06737c440e6340d2c82e47881166bba81756feab` |
| `nano_q8_meta.h` | front tensor offsets and shapes, read at load time | 6,374 | `5758d1c667f048534fc25628367542eb027a32c9ac5f287a7ada1f1f1c4dc4ef` |
| `piper-phoneme-config.json` | phoneme ids, vowel clusters and espeak voice of the source Piper voice | 6,455 | `e5bb7410dcbbcc0be6f4544f6bc66612b315ab5cb3099ec44bb46d860bc7cca9` |
| `meta.json` | file names, sizes, sha256 and frontend settings | 696 | `79de377b6beff45c5b6c2ee0e6e1229f169f8d21cb8b71394afef02ce0bb8408` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## Licence and attribution

Source voice data: Thorsten-Voice (https://github.com/thorstenMueller/Thorsten-Voice), CC0. No attribution is required.

The code that runs the voice is GPL-3.0-or-later, like the rest of this repository.

## Checks

- JS against the Python `sanotts` package on the held-out sentences of the source voice's text set: phoneme ids exact on 382/382; durations identical on every row; audio within 3.3e-4 on three rows (`node tools/verify_nano_front_node.mjs`, fixture `tools/fixtures/nano_front_golden`).
- Whisper word error rate on 200 held-out sentences, plain / with symbols: 8.33% / 11.41%.

## Use

Serve this folder as `voices/german-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
