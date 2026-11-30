# Hindi nano voice (`hindi-nano`)

A 109,630-parameter Hindi voice at 24 kHz for the browser demo and the `sanotts-web` npm package. It uses the phoneme ids of the Piper voice `hi_IN-pratham-medium` (espeak voice `hi`). `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the decoder in `nano_dsp.js`.

## Files

| File | What it is | Bytes | SHA-256 |
|---|---|---:|---|
| `front_q8.bin` | int8 duration and acoustic front end | 97,168 | `08872cb6cb38705269425557e6148baadaca947b4fcd3218e66c914e5d5ac5e1` |
| `dsp_decoder.npz` | float16 harmonic-plus-noise decoder | 104,164 | `2d70dfedf30c798e124bed6a3b2fe47978f0a347ab4dae3c4b248c22585ebe7a` |
| `nano_q8_meta.h` | front tensor offsets and shapes, read at load time | 6,374 | `6b791e9d9e194573dce8af93b98bd031d814f0409bfb609d4783e671b4ca641a` |
| `piper-phoneme-config.json` | phoneme ids, vowel clusters and espeak voice of the source Piper voice | 4,970 | `b68edd2cd7950dd436314013b7cd12e9699e5a3f6fe5af5af94294cf6aa7b9fd` |
| `meta.json` | file names, sizes, sha256 and frontend settings | 790 | `f3cb3662813dae53e200415e7f8f3ad3f9a1a125cbc7ca0495c81dbcf4bcefeb` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## Licence and attribution

Source voice data: pratham (https://github.com/PravalX; text from https://github.com/AI4Bharat/indicnlp_corpus). Licence: CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/): **non-commercial use only**, share-alike, attribution required.

The code that runs the voice is GPL-3.0-or-later, like the rest of this repository.

## Checks

- JS against the Python `sanotts` package on the held-out sentences of the source voice's text set: phoneme ids exact on 378/382 (the four misses are Devanagari digits after a hyphen (e.g. `मार्क-२`), where the WebAssembly phonemizer drops some word spaces); durations identical on every row; audio within 3.3e-4 on three rows (`node tools/verify_nano_voice_node.mjs --voice hindi-nano`, fixture `tools/fixtures/hindi_nano_golden`).
- Whisper word error rate on 200 held-out sentences, plain / with symbols: 10.73% / 14.43%.

## Use

Serve this folder as `voices/hindi-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
