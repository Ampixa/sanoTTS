# Italian nano voice (`italian-nano`)

A 110,143-parameter Italian voice at 24 kHz for the browser demo and the `sanotts-web` npm package (espeak voice `it`). `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the harmonic-plus-noise decoder in `nano_dsp.js`.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `68e34cdb0ab6eb0893e501143478b4b922775107bf4fd742b50f0c47a8c4eacb` |
| `front_q8.bin` | 99,216 | `af3f832dc514c228b0b8674520467596af82c7785e49b0876e8b39edf0bf4b31` |
| `meta.json` | 792 | `c7632edd946331b1aafb37a3d49e9465716b68ff7c3490aacc12a44405bae2bf` |
| `nano_q8_meta.h` | 6,374 | `6badc0292f752dd295729417a24a0779356c96038b54b30202b38c84b1cf09e4` |
| `piper-phoneme-config.json` | 3,748 | `601eb622db7899b0add45960f9dc7a0856d9e0fb7bc586163e2b40085eaffdf7` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/italian-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
