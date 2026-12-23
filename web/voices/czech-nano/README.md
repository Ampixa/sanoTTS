# Czech nano voice (`czech-nano`)

A 110,143-parameter Czech voice at 24 kHz for the browser demo and the `sanotts-web` npm package. `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18` (espeak voice `cs`), the int8 front end in `nano_front.js`, and the harmonic-plus-noise decoder in `nano_dsp.js`.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `cb99316353a5d98fe8cf8af9377ace98d70b3a993f5cba827c253efa8423eafa` |
| `front_q8.bin` | 99,216 | `3620097581914c924c21e58e2f0ec57041cd8b34e00affcc44a86325504dff24` |
| `meta.json` | 790 | `0a5342f9aeb89b0f4e97dca132429248309f2d449db199d88680eb0fadd0b251` |
| `nano_q8_meta.h` | 6,374 | `3f83d417cf4451ab56eaffa7e476e71e7b56dfe944b4ac137ee45d4fa0a0ccbd` |
| `piper-phoneme-config.json` | 6,154 | `0f3e02a631b1c17b4d6bb2fda7f113d5d52788c6494884f4e376b4b6f50cea1e` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## License & Attribution

Source dataset (OHF-Voice/voice-datasets): CC0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/czech-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
