# Tamil nano voice (`tamil-nano`)

A 110,143-parameter Tamil voice at 24 kHz for the browser demo and the `sanotts-web` npm package. Piper 1.8 ids from `snt_g2p_piper18` (espeak voice `ta`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `7599d493ba456c28dcdec191097a26b63c3e197759a6f6bb62277f91b9610231` |
| `front_q8.bin` | 99,216 | `27543b59a0829bc9cadd3bc0cca97486cd996cdb570368d314a846bc9cd50886` |
| `meta.json` | 790 | `5cce9a88b55919f31bf0bd3b60d8e0196e76901ee25b2a566a2330d6b54cd502` |
| `nano_q8_meta.h` | 6,374 | `e83d5d1fa093ba5807a73000e30e113bb34dc4d68ab625fdb24a31eb5574c261` |
| `piper-phoneme-config.json` | 7,036 | `f6eea46edf7d9b055b4630baa0f6b1ad86c09d858a981815780c61f906404846` |

## License & Attribution

Source dataset (OpenSLR 65 / Google Indic): CC-BY-SA-4.0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/tamil-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
