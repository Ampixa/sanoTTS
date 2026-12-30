# mms-cuc-nano (Usila Chinantec, 105,887 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Usila Chinantec** (`cuc`), distilled from `facebook/mms-tts-cuc` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,472 | `84164f957a24e639e162188decd81139ce626c6a75e373badfb2c9d231064021` |
| `meta.json` | 1,104 | `1c0a2e41e0821764de0c41a8c48abba46268023eb15c9daf4ece37eddf2463d1` |
| `nano_q8_meta.h` | 6,409 | `711b33e37492cd4223f74e7432c060bc6ea95ed5cf281d9f21ce9fd0d14aa664` |
| `vocab.json` | 878 | `55858a3d840ecaacd8c8500b1bae6870007bbb886dcef719a2fb03dcc83a82fc` |

## License & Attribution

Teacher model `facebook/mms-tts-cuc` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Download the FREE Bible.is app for your iPhone, iPad, or Android device.View in the" --voice cuc-nano`.
