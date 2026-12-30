# mms-cnl-nano (Lalana Chinantec, 106,257 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Lalana Chinantec** (`cnl`), distilled from `facebook/mms-tts-cnl` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,960 | `e9073d2602484c20e34a7ef195b8c8b0b645f75f17c6943cf9167272a96339bd` |
| `meta.json` | 1,104 | `ffcd7158d7c44ed8844c7de8ff1f62071e849afe4410f07a4015b26831502474` |
| `nano_q8_meta.h` | 6,409 | `e946c998eb93117882d6d57485256394dd351c4f864f76abc0eb738e579d5dcb` |
| `vocab.json` | 949 | `18ec86b70ec1eb1eda6d945da64ba20257bff18e6b90889ff19f0f4af038c743` |

## License & Attribution

Teacher model `facebook/mms-tts-cnl` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Download the FREE Bible.is app for your iPhone, iPad, or Android device.View in the" --voice cnl-nano`.
