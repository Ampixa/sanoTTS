# English (Kristin) nano voice (`kristin-nano`)

A 109,630-parameter English (Kristin) voice at 24 kHz for the browser demo and the `sanotts-web` npm package (espeak voice `en`). `web/nano_piper_voice.js` plays it: Piper 1.8 ids from `snt_g2p_piper18`, the int8 front end in `nano_front.js`, and the harmonic-plus-noise decoder in `nano_dsp.js`.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `98378f23d19f5db2e7090ae01097f497891d5d053ef1c392b6abb9550baa0770` |
| `front_q8.bin` | 97,168 | `3fb3bd3abad35e2390a52d86a0b627e9099f37e6a8f0593582a5e7fbe62cb1b1` |
| `meta.json` | 792 | `4a01db38cb22e78c18d7e4d223d808a635915e0689b9308572edca57574bef69` |
| `nano_q8_meta.h` | 6,374 | `f0828cddcee97ea372fb26a6ec5bd9fc43bdd299cbabcda7be1c08e0292d9c79` |
| `piper-phoneme-config.json` | 3,551 | `dff6b2c3caa75fde65d8c9cc202e4fb9fcc5750330d8854c19da37ab08d12d0c` |

The page and the npm package check each weight file's size and sha256 against `meta.json`.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/kristin-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
