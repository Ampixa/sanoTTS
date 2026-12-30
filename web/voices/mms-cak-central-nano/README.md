# mms-cak-dialect_central-nano (Kaqchikel (Central), 106,257 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kaqchikel (Central)** (`cak-dialect_central`), distilled from `facebook/mms-tts-cak-dialect_central` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,960 | `ece31330b40c350b4c60c1894fb86c21e88da82a5aa397b89e3b79a4a232ff67` |
| `meta.json` | 1,136 | `bc800881bdf3a47ec134d80381394b46e1e4adf867cfc7fe15726d07ba5c767c` |
| `nano_q8_meta.h` | 6,409 | `e946c998eb93117882d6d57485256394dd351c4f864f76abc0eb738e579d5dcb` |
| `vocab.json` | 974 | `1e5775ac5a46c41cf4495231e8fe2adc49a7ca003e42f0187a6900ca5ffce31a` |

## License & Attribution

Teacher model `facebook/mms-tts-cak-dialect_central` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "31 Chirij ri' k'o k'a jun sacerdote xulan-pe chuqa' chupan ri bey ri'." --voice cak-central-nano`.
