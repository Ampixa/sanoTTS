# Vietnamese nano voice (`vietnamese-nano`)

A 110,143-parameter Vietnamese voice at 24 kHz for the browser demo and the `sanotts-web` npm package (espeak voice `vi`). `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the harmonic-plus-noise decoder in `nano_dsp.js`.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `f8168bebe6b0d59796a4bae73c9d15d28cff2d4b8d2088a5da89fc5c90243f04` |
| `front_q8.bin` | 99,216 | `7fe3833a3e96ca2fa4d6e9b7b12b7903b9f703c9fba61f69eac90bf0d3f68bab` |
| `meta.json` | 795 | `f7a8a4f68991a56ecabf8fe688a105f09801450d2c9d6c6d5df6a75c55a406db` |
| `nano_q8_meta.h` | 6,375 | `1b6a589d384ee5e93950097cd04a243fb23c6fc43d0f628623db0d5c14fc6d4d` |
| `piper-phoneme-config.json` | 3,909 | `879bc07b2f4c7f09e943945d286f452ccaee70103a4ac6964d6ff30e63f2d51d` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/vietnamese-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
