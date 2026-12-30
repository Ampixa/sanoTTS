# mms-cpa-nano (Palantla Chinantec, 106,035 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Palantla Chinantec** (`cpa`), distilled from `facebook/mms-tts-cpa` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,064 | `f09dd1edc72887807c56913cfb957d8b5cc6c4d6636acb5c32399311b39a7ba5` |
| `meta.json` | 1,104 | `755c6308632cc69d1c1e9f40fec939db729663ed4fba0c56e8e36018b895ab8c` |
| `nano_q8_meta.h` | 6,409 | `53eb5364a99468a59daef060ec53c6dce3295c2dbfdd1499411df08f4edad0be` |
| `vocab.json` | 908 | `2fb3e2d4d9ef8a5a7a8a9de8337c8b667506348cfad189168ccc37740f6658cd` |

## License & Attribution

Teacher model `facebook/mms-tts-cpa` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Download the FREE Bible.is app for your iPhone, iPad, or Android device.View in the" --voice cpa-nano`.
