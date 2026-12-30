# mms-daa-nano (Dangaléat, 105,221 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Dangaléat** (`daa`), distilled from `facebook/mms-tts-daa` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,816 | `28f0ad7833a491954f508bffd9510ef17d8edf8d5d907f4b24cb734a67f348a0` |
| `meta.json` | 1,104 | `71ef04e69ba49fd79169623031bea5db191f4ad50ca7c4ea3d8fe516821e8b29` |
| `nano_q8_meta.h` | 6,404 | `fb534e58df766277870e45c51aec76ff14c14e43db3755a27215f19d6f80e947` |
| `vocab.json` | 758 | `b20560967c143873a6d68d85fe0ad59f18023bdcba242dd7cbc5400510860048` |

## License & Attribution

Teacher model `facebook/mms-tts-daa` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ŋuur kuuk gidiy ɓerrina wala gee kuuk ŋu obtu maala gasaaɗo pey waan ka gidiyco." --voice daa-nano`.
