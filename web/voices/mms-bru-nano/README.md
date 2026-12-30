# mms-bru-nano (Eastern Bru, 106,479 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Eastern Bru** (`bru`), distilled from `facebook/mms-tts-bru` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,840 | `2a53b7bc0d67d3f998a8288eba12aeb9f36c30c20d67cb3318144a123a0f8f13` |
| `meta.json` | 1,104 | `7ef1bb4e5c30e0d0fde04b8f8a0e8e593f1965b2fd68c899ffb6e4cf14413307` |
| `nano_q8_meta.h` | 6,409 | `fa40a4c034d1ccc70d7cf81b1b17dfd64ff07c43f9b14b787cb6ac476f9eabbc` |
| `vocab.json` | 1,007 | `d78444c778a38fc7896baf3c71e6d1a31da5a294b3cd56785ff58232d3af0f78` |

## License & Attribution

Teacher model `facebook/mms-tts-bru` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "luon ao uoc duoc lam quen va khong khoi ban long." --voice bru-nano`.
