# Nepali nano voice (`nepali-nano`)

A 110,143-parameter Nepali voice at 24 kHz for the browser demo and the `sanotts-web` npm package (espeak voice `ne`). `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the harmonic-plus-noise decoder in `nano_dsp.js`.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `6c06dfd26aba4e4758891d24023003bbb49b11c80e20157b860ac26ad94516d6` |
| `front_q8.bin` | 99,216 | `70fb024c984e64e4a14ffa7b73323d60ea7e675b058545c1cebbb96dcb4085e7` |
| `meta.json` | 791 | `5732ae81c294d79a9ef708323cd273d713769f93266dbdadfb64ebb768073dcc` |
| `nano_q8_meta.h` | 6,374 | `f52c6b13f01535caf55f49edcd9bd09dc028ff3c4e46d3dcb04fb60c3f8dcc4a` |
| `piper-phoneme-config.json` | 3,907 | `11f86ee8ae0305bd7f0bf5819b6ad61c4581e48ab535a0024f2f766e766cfa9c` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/nepali-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
