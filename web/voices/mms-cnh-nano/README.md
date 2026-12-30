# mms-cnh-nano (Hakha Chin, 105,147 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Hakha Chin** (`cnh`), distilled from `facebook/mms-tts-cnh` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `6b70759ae9f676845ef6ffd7ab19f17502a0a6056564c61075adb25c1ff53934` |
| `meta.json` | 1,104 | `1604d6af08ade78ca1340b41322cd8ffbc3076266248e86db7eba6c7708aee74` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 744 | `2e0128fc87161f34d83bee0e1fcf6b3f41c9408b504b877f47f36f30642f13d4` |

## License & Attribution

Teacher model `facebook/mms-tts-cnh` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ceencerh cite phulh te ceo khi a ei khawh mi a rak si." --voice cnh-nano`.
