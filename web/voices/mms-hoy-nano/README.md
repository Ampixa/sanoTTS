# mms-hoy-nano (Holiya, 107,441 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Holiya** (`hoy`), distilled from `facebook/mms-tts-hoy` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 189,696 | `eee317d8454807697293346a179684935903a7ab39794d658b5bc1b3db0c9856` |
| `meta.json` | 1,104 | `f98726df114778bc2baa4ee46e45a2df4e3fd254c54c59f2e62a90059abe7086` |
| `nano_q8_meta.h` | 6,411 | `5bf14eae602cf9d4682d99f9ad5b269f2f9b6f8ad12786958f2d3989d7f57fdd` |
| `vocab.json` | 1,257 | `76a1de4a202895094f6bb7304801b1932dd592fcd09a4fd8386c4e214096e77e` |

## License & Attribution

Teacher model `facebook/mms-tts-hoy` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "इक पोहचुस्कु आगा समय टु मसीह ताका चौदा पीढ़ी आदव." --voice hoy-nano`.
