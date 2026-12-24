# Ukrainian nano voice (`ukrainian-nano`)

A 109,459-parameter Ukrainian voice at 24 kHz for the browser demo and the `sanotts-web` npm package. Piper 1.8 ids from `snt_g2p_piper18` (espeak voice `uk`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `e9bc9af663bdf7d6f788aee28cec25df95551804453cb3d0695dc94b7232d4e0` |
| `front_q8.bin` | 96,480 | `b7e7cfe7c70bac35721a901c9d9ffd6da365dc6c5633293d0e883aeb4aef0501` |
| `meta.json` | 794 | `af2070a29760a6b091dba03241e31483cf09ce16b4cd5670bdcaff8c1df7bbe1` |
| `nano_q8_meta.h` | 6,374 | `62c153e5d2b18d89b32459792e8c5c75dcbd84d1ec2a66e208229901355841ca` |
| `piper-phoneme-config.json` | 4,904 | `b5db6b4efb02d4a0e8f128253fd64e82dfa72d1105e9060b0c6fd9610eec6a4f` |

## License & Attribution

Source dataset (Ukrainian TTS / Mykyta): Apache-2.0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/ukrainian-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
