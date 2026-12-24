# Marathi nano voice (`marathi-nano`)

A 110,143-parameter Marathi voice at 24 kHz for the browser demo and the `sanotts-web` npm package. Piper 1.8 ids from `snt_g2p_piper18` (espeak voice `mr`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `008efb7501fb8360a24453468966a8c9cd8705a7be0932bc1176005864d0cb9f` |
| `front_q8.bin` | 99,216 | `b868a1ee9c2ff73d9ac586189d6eb8af60fc93f32e14adba182569b68595527a` |
| `meta.json` | 792 | `cf488744e853f0da8b93dcb39672a443e1285f2764b7df3fcf262596a322d0e8` |
| `nano_q8_meta.h` | 6,374 | `e83d5d1fa093ba5807a73000e30e113bb34dc4d68ab625fdb24a31eb5574c261` |
| `piper-phoneme-config.json` | 6,467 | `69f67397abae6715d0f44366437817d7cbf8b3d72fe293be07d712f5979b05cc` |

## License & Attribution

Source dataset (OpenSLR 64 / Google Indic): CC-BY-SA-4.0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/marathi-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
