# mms-cbu-nano (Candoshi-Shapra, 106,183 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Candoshi-Shapra** (`cbu`), distilled from `facebook/mms-tts-cbu` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,656 | `f8163bb3058195d01e9f9166af0b10e285c5490d3dfd61166e4ce24f7abc4c36` |
| `meta.json` | 1,104 | `2d1251f5aff48558c3d171fa41523b8c07bb0aa3c211152a19feff8e46a5fd0b` |
| `nano_q8_meta.h` | 6,409 | `14c42e41bee852c0ddea03c0cc2c4c14cfb0c1349ed4717f013e741344ae9c64` |
| `vocab.json` | 927 | `ac1a2ef4a0fb136673eb38cd5c8cbfa4155bec792ec67770614a43655cfab197` |

## License & Attribution

Teacher model `facebook/mms-tts-cbu` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Pachidkinarich -Ancha yotarita -atiniya ichigoroní." --voice cbu-nano`.
