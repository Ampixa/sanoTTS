# English (HFC) 26k voice (`en-hfc-26k`)

A 26,435-parameter English (HFC) voice at 24 kHz for the browser demo and the `sanotts-web` npm package (espeak voice `en-us`). `web/tiny_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, then one float16 network driving the harmonic-plus-noise synthesizer in `nano_dsp.js`. The file also stores the synthesizer's 80 phase constants (26,515 numbers in all).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `tiny_f16.bin` | 53,254 | `66976709c89539ae4420beb34b613943cee1fdfbfddc1deb7b7376daa3977b4e` |
| `piper-phoneme-config.json` | 6,385 | `8c7ed7408e7a37602ad6aff4785f44ecb69616b0153ec6a23e920713eba51fac` |
| `meta.json` | 706 | `a1e6b52b23794cf9ae6f4abcc2de5a0e1cb82fc7acb14307af10685ae498d970` |

The page and the npm package check the weight file's size and sha256 against `meta.json`. The text front it needs, `snt_g2p_piper18.{js,wasm,data}` (11,978,299 bytes), is shared with the nano voices.

## Checks

`npmpkg/test/tiny.test.mjs` (part of `npm test`) against the numpy runtime `pypkg/sanotts/nano_tiny.py`: durations identical, audio correlation >= 0.999 against numpy, streamed pieces equal the whole render, and text -> ids exact on 388 held-out English rows (`tools/fixtures/en_hfc_26k_ids/`).

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/en-hfc-26k/` beside the page, or under the same path on a voice host. In the npm package: `tts.synthesize(text, { voice: 'en-hfc-26k' })`.
