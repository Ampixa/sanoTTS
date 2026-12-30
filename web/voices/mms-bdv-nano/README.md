# mms-bdv-nano (Bodo Parja, 105,813 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Bodo Parja** (`bdv`), distilled from `facebook/mms-tts-bdv` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,184 | `339eaf171b288584141ed184f18ace29f924be4a7869941aa94001dd7feaa337` |
| `meta.json` | 1,104 | `11d61f372a8b310142806cee688a4b329160d3b483de5dd17ea863f75d07b21e` |
| `nano_q8_meta.h` | 6,408 | `8e34199a7440819656cd8ebd360e029e266842fd3c82159e12f32f1f2b3f20cb` |
| `vocab.json` | 929 | `b4954a9eefcfe563bfe1ce04ca259ec96989f8e574f68193f060421e1d3625ea` |

## License & Attribution

Teacher model `facebook/mms-tts-bdv` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "ସେମଃନ୍ ସେ ତାରାକେ ଦଃକି ବଃଡେ ସଃର୍ଦା ଅୟଃଲାୟ୍‌ ।" --voice bdv-nano`.
