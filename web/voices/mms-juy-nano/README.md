# mms-juy-nano (Juray, 105,813 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Juray** (`juy`), distilled from `facebook/mms-tts-juy` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,184 | `07b3a62dc8d941bd82e150355e5d412aa110e5529a33add294f5c84557ef18f7` |
| `meta.json` | 1,104 | `15d2786b4c73fe7390b435c23acbe838027b94801d8fa2e67c50e21e44aaf116` |
| `nano_q8_meta.h` | 6,408 | `8e34199a7440819656cd8ebd360e029e266842fd3c82159e12f32f1f2b3f20cb` |
| `vocab.json` | 929 | `b2284cf25c39bd6caa305417c27be7ea09baaaf78400ab7b0764f01ab6766372` |

## License & Attribution

Teacher model `facebook/mms-tts-juy` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "ଆମ୍ୱେଞ୍ଜି ଇସ୍ୱରନ୍‌ ଡ ତଙ୍କାନ୍‌ ବାଗୁଞ୍ଜି ଆ କମ୍ୱାରିମର୍‌ ଡେଲେ ଏଃର୍ରପ୍ତିଏ ।" --voice juy-nano`.
