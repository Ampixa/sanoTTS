# mms-bpr-nano (Koronadal Blaan, 105,887 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Koronadal Blaan** (`bpr`), distilled from `facebook/mms-tts-bpr` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,472 | `c49f4433a4fb09fb2b136c800be0d9088c6bdc11d8cb65fb2ad49d8d15201c5c` |
| `meta.json` | 1,104 | `074d6b2c20f1a01859ed297cdc2ad40f6fea6dab0182beebecdbfc948cb59ad1` |
| `nano_q8_meta.h` | 6,409 | `711b33e37492cd4223f74e7432c060bc6ea95ed5cf281d9f21ce9fd0d14aa664` |
| `vocab.json` | 877 | `b2d7f696bf00a949355b51a82c3b82b3de377009b732bee72ae030276e2e4e75` |

## License & Attribution

Teacher model `facebook/mms-tts-bpr` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "1 Ani i katbù i Fye Tulen gablà ku Dyisas Krayst, dunan Ngà i Dwata." --voice bpr-nano`.
