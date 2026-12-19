# Russian nano voice (`russian-nano`)

A 109,288-parameter Russian voice at 24 kHz for the browser demo and the `sanotts-web` npm package (espeak voice `ru`). `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the harmonic-plus-noise decoder in `nano_dsp.js`.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `bc9c1e0c6b60fc2f6cc0870bdd4261c8133830d3764ed549b3d6391a953e3b1a` |
| `front_q8.bin` | 95,808 | `db840995bd2f0349e94e3040d7413d154e848c212aded0226418d9c5164f0ad5` |
| `meta.json` | 792 | `f9edbd86235751901e706c6106fb0d83b27d089e35ea1fd8812dac8b32637da2` |
| `nano_q8_meta.h` | 6,374 | `9dcd76a3072d3d3cae166a9b3b470831bdf6a328da32e7ac63a08d8db53823cf` |
| `piper-phoneme-config.json` | 3,420 | `238a9ba5d1a83c8057abdf494227802b0a404fbb2678883992ca4ee9072cbc6b` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/russian-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
