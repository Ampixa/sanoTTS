# Portuguese (Brazil) nano voice (`portuguese-nano`)

A 110,143-parameter Portuguese (Brazil) voice at 24 kHz for the browser demo and the `sanotts-web` npm package. `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18` (espeak voice `pt-br`), the int8 front end in `nano_front.js`, and the harmonic-plus-noise decoder in `nano_dsp.js`.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `425dea228e50a2f489c499361429e8572437bb98dd82402a8cd35758850389a4` |
| `front_q8.bin` | 99,216 | `18e4251f906e36ba76eb0402f51b1dfa8864efed3d17f3349c02b06fc401c008` |
| `meta.json` | 798 | `a04a14b476f6f097aca000a3054eba74164e4a0147e7c45a33dc5c4a265f5331` |
| `nano_q8_meta.h` | 6,374 | `c8ae9e48afdf2f1393d2ff0f0348db31199f9d982ab06f33891c5f1dfd927bbd` |
| `piper-phoneme-config.json` | 6,256 | `28c27ae86debf5e304176c5be533bbb3a483e456f42272eeb7dbfede48dae741` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## License & Attribution

Source dataset (OHF-Voice/voice-datasets): CC0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/portuguese-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
