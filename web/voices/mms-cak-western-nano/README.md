# mms-cak-dialect_western-nano (Kaqchikel (Western), 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kaqchikel (Western)** (`cak-dialect_western`), distilled from `facebook/mms-tts-cak-dialect_western` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `7ab19b26f1b132e2e41213f963fe84c5523a39a31b9e0d078825d684d3937b27` |
| `meta.json` | 1,136 | `e710048c402f01617807d22d0108931d09fe79a5d05c20e237b71fe0f965e5bd` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 856 | `762a82fe7c1fb84b141c9cf1f7732cd9d7cd419ffdf4b531c7a63b4a7f6a7e68` |

## License & Attribution

Teacher model `facebook/mms-tts-cak-dialect_western` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Can chupan c'a ri Luz quix'in-ve, mientras c'a c'o iviq'uin." --voice cak-western-nano`.
