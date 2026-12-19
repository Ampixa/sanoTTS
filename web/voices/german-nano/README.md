# German nano voice (`german-nano`)

A 110,143-parameter German voice at 24 kHz for the browser demo and the `sanotts-web` npm package (espeak voice `de`). `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the harmonic-plus-noise decoder in `nano_dsp.js`.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `0952a981910f7da26a3af93d06737c440e6340d2c82e47881166bba81756feab` |
| `front_q8.bin` | 99,216 | `33a0ef1676b94cc4a75f0f129058d16767378dc977d82642e23c1b145b8f0d48` |
| `meta.json` | 791 | `21be2b40c47489e1d4edd353f5da2994585f68ea642b341b5a5fe5b665e9f33c` |
| `nano_q8_meta.h` | 6,374 | `5758d1c667f048534fc25628367542eb027a32c9ac5f287a7ada1f1f1c4dc4ef` |
| `piper-phoneme-config.json` | 3,898 | `2ade2f85a9c8559bcfefdd5e9e69aa2588720de308056de916f7a9c139cc6c02` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/german-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
