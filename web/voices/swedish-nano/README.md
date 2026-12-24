# Swedish nano voice (`swedish-nano`)

A 108,091-parameter Swedish voice at 24 kHz for the browser demo and the `sanotts-web` npm package. Piper 1.8 ids from `snt_g2p_piper18` (espeak voice `sv`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `bfd680c46edc2d2c8546ae9fd8a55eefbaf3ea5c0ea47f66fd62b489ae720acd` |
| `front_q8.bin` | 91,008 | `ffe14de1d0a5cfae7cd3db9231d981f59d59bca35b177c70d1b0c5fae4916316` |
| `meta.json` | 792 | `45ff1b8239fd5d3a50011c062b29d783d0bf4fd8e45d9aafc550f70bfc6b1c4f` |
| `nano_q8_meta.h` | 6,374 | `3e5b8ef4d1ea79bb9341f7c78bcb5eaa467c0da51812c5d921422eef4a314179` |
| `piper-phoneme-config.json` | 4,157 | `d45dd74cbb4eca58694bf04a97e243044092476f28a55ae26424f0653086980a` |

## License & Attribution

Source dataset (NST Swedish): CC0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Serve this folder as `voices/swedish-nano/` beside the page, or under the same path on a voice host. `meta.json` names every file.
