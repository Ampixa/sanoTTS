# Spanish nano voice (`spanish-nano`)

A 110,143-parameter Spanish voice at 24 kHz for the browser demo and the `sanotts-web` npm package (espeak voice `es`). `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the harmonic-plus-noise decoder in `nano_dsp.js`.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `e29cec1a4f5110e0fb3bfe5764f14ed477e76ee4fc5ab81e75b258ea80558066` |
| `front_q8.bin` | 99,216 | `6b42ea504266c549d5720d01260bb11f50d465db3ddcadd6d09db58fb93cd09f` |
| `meta.json` | 792 | `b1e0e5113782373bb5e8b9f2d889dc450d14d7e5cf4cee3c85c3eb15f27a3483` |
| `nano_q8_meta.h` | 6,374 | `94544dea918f2453947616dca571fb6d0782ab84643d325a9738435a7d0e7d8b` |
| `piper-phoneme-config.json` | 3,898 | `d8866d370ff1e36edb5d50490268a0d324cbe8420d38f40ce9c2c18058544ac1` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/spanish-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
