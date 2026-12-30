# mms-atg-nano (Ivbie North-Okpela-Arhe, 106,627 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Ivbie North-Okpela-Arhe** (`atg`), distilled from `facebook/mms-tts-atg` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 186,432 | `40b9c276640e9fc03d535f6669f16a7ed9485c0b0c079b62373a81a211c7d607` |
| `meta.json` | 1,104 | `22dd0bf4b0d987091a4dab66662dd6725e73202b09eb152baf6847e51d43a953` |
| `nano_q8_meta.h` | 6,409 | `d85eb4928b7566771b7ea29750ed42c1f70680a4ea37dd3eca577d707666f2ed` |
| `vocab.json` | 1,017 | `9dfb82af469d0f96886f3d1ec7a32385b9140677f801fd3e53419624a90a6146` |

## License & Attribution

Teacher model `facebook/mms-tts-atg` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ighọ eni iyẹmhẹ ọkphaghiẹ e ti wẹ gbili ashini a ri ẹlẹmhi Iburu ẹ lui Amagẹdọ." --voice atg-nano`.
