# Dutch nano voice (`dutch-nano`)

A 110,143-parameter Dutch voice at 24 kHz for the browser demo and the `sanotts-web` npm package. Piper 1.8 ids from `snt_g2p_piper18` (espeak voice `nl`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `b93d491dd195e0d841743a11b6a8beab75ee1e59b5e2ad8b80c255760c263ac7` |
| `front_q8.bin` | 99,216 | `105629d5a52d550c89c5350ab1051fad820bd2a2beddf9eb43ec6d6e743584de` |
| `meta.json` | 790 | `5aff221694a9d5727e5e98870aaf8276ab9025e0ace26685601eeaa5221d14c8` |
| `nano_q8_meta.h` | 6,374 | `d0e9806c2fb67adce593bbe705390d1d8025e37351b9771ad690558924a37cf1` |
| `piper-phoneme-config.json` | 6,288 | `eaf09475a6b62191e2f3045202d63b9eb77d5f9769cf2de2f12d4d3c046bf3ac` |

## License & Attribution

Source dataset (NL Pim / Piper): CC0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/dutch-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
