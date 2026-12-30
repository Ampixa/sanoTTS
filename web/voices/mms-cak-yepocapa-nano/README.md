# mms-cak-dialect_yepocapa-nano (Kaqchikel (Yepocapa), 105,073 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kaqchikel (Yepocapa)** (`cak-dialect_yepocapa`), distilled from `facebook/mms-tts-cak-dialect_yepocapa` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,224 | `154a51d9b17465ee1c59353a97da4b971533636264207281c284448662b294da` |
| `meta.json` | 1,138 | `8c81793270eedf6d2c3d02f2d435b283db00eba6255e95956f04d9ef3dfdad6b` |
| `nano_q8_meta.h` | 6,401 | `659e11a1b839ab2270bb72e219bc4eb8f5c4abe91d3b8b2e79a2ac55085ff7ca` |
| `vocab.json` | 761 | `42213f3dd6b303495a3ab73922586bbae49e5608f48e95a08fac884ca9b9a516` |

## License & Attribution

Teacher model `facebook/mms-tts-cak-dialect_yepocapa` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Can chupan c'a ri Luz quix'in-ve, mientras c'a c'o iviq'uin." --voice cak-yepocapa-nano`.
