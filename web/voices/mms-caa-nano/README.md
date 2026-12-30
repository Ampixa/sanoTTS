# mms-caa-nano (Chortí, 106,257 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Chortí** (`caa`), distilled from `facebook/mms-tts-caa` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,960 | `69530791c20880aaae002791dbbbbe639b0492ed1282950324535b5273674c0b` |
| `meta.json` | 1,104 | `a3049dc413167240798bb46c6a987b91872a0cbc33d4c3da26252164e6e7907e` |
| `nano_q8_meta.h` | 6,409 | `e946c998eb93117882d6d57485256394dd351c4f864f76abc0eb738e579d5dcb` |
| `vocab.json` | 942 | `7cddcdf9bcd29c1e4d0fb88eac27c6a7dda1c816418f211017a4c6845814e3c2` |

## License & Attribution

Teacher model `facebook/mms-tts-caa` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "1 Pues jax era tunor uc'ab'ob' utata viejob'irob' Cawinquirar Jesucristo." --voice caa-nano`.
