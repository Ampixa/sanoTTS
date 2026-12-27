# Welsh nano voice (`cy-nano`)

A 109,630-parameter Welsh studio voice at 24 kHz. Piper 1.9 ids (`phoneme_type: espeak`, voice `cy`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `a8f9f8c5acd53375d2c1f569269b67e57a25b6167a0c5bbb960e65f5bb02b3be` |
| `front_q8.bin` | 97,168 | `260c6eb1bc49eb24247687ed87ff1dc6d118b3a6197ea0f69fbf80072e6970ef` |
| `meta.json` | 790 | `61876979590c158b5653442324c60abdd49d5329a420a6909af210013d771fb8` |
| `nano_q8_meta.h` | 6,374 | `6cb8a261225f773f9e8a59bb92b1df448f0276654f933021ecc4c6e5a3b10000` |
| `piper-phoneme-config.json` | 4,975 | `b31d2cfa51cd5709371a2346860b409b24eceec1a290235cb9299cff8a9c34c0` |

## License & Attribution

Source dataset (Bangor Techiaith Corpws Talentau Llais): CC0 1.0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice cy-nano`).
