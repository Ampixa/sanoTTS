# mms-fao-nano (Faroese, 105,665 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Faroese** (`fao`), distilled from `facebook/mms-tts-fao` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,592 | `c86a6da13db43b1cf2498df4d66b753073e2808a999aca16833901d7ebeef049` |
| `meta.json` | 1,104 | `a9e86caa906548aa31c0f0a96cfd4a7dec73bce13bac44024f348ed6acdbddbe` |
| `nano_q8_meta.h` | 6,405 | `7446fd4ddcbe392ba83f17495fe0512a8d1032d8e58353e3becedaa877a40b98` |
| `vocab.json` | 841 | `ed5876b8bf1fa8b30d5b9a26f021ff0e3fa31d9bf0db8eaeef00e22fa424c26f` |

## License & Attribution

Teacher model `facebook/mms-tts-fao` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ídnaðarlondini eru í høvuðsheitinum tey ríku londini í Vesturheiminum." --voice fao-nano`.
