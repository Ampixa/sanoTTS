# Italian nano voice (`italian-nano`)

A 110,143-parameter Italian voice at 24 kHz for the browser demo and the `sanotts-web` npm package. It uses the phoneme ids of the Piper voice `it_IT-serena-medium` (espeak voice `it`). `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the decoder in `nano_dsp.js`.

## Files

| File | What it is | Bytes | SHA-256 |
|---|---|---:|---|
| `front_q8.bin` | int8 duration and acoustic front end | 99,216 | `af3f832dc514c228b0b8674520467596af82c7785e49b0876e8b39edf0bf4b31` |
| `dsp_decoder.npz` | float16 harmonic-plus-noise decoder | 104,164 | `68e34cdb0ab6eb0893e501143478b4b922775107bf4fd742b50f0c47a8c4eacb` |
| `nano_q8_meta.h` | front tensor offsets and shapes, read at load time | 6,374 | `6badc0292f752dd295729417a24a0779356c96038b54b30202b38c84b1cf09e4` |
| `piper-phoneme-config.json` | phoneme ids, vowel clusters and espeak voice of the source Piper voice | 5,254 | `14cb4995874138b2792ae07753b5540942124761af9ae6609f9b520f28837881` |
| `meta.json` | file names, sizes, sha256 and frontend settings | 792 | `c7632edd946331b1aafb37a3d49e9465716b68ff7c3490aacc12a44405bae2bf` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## Licence and attribution

Source voice data: serena-synthetic-it-27h (https://huggingface.co/datasets/committa/serena-synthetic-it-27h). Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). **Attribution required** wherever this voice is offered or redistributed.

The code that runs the voice is GPL-3.0-or-later, like the rest of this repository.

## Checks

- JS against the Python `sanotts` package on the held-out sentences of the source voice's text set: phoneme ids exact on 386/386; durations identical on every row; audio within 3.3e-4 on three rows (`node tools/verify_nano_voice_node.mjs --voice italian-nano`, fixture `tools/fixtures/italian_nano_golden`).
- Whisper word error rate on 200 held-out sentences, plain / with symbols: 4.95% / 6.69%.

## Use

Serve this folder as `voices/italian-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
