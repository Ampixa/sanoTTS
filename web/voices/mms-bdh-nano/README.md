# mms-bdh-nano (Baka (South Sudan), 105,813 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Baka (South Sudan)** (`bdh`), distilled from `facebook/mms-tts-bdh` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,184 | `3ef61a62d6cc5012a27d285c4f3fdf6c96967beb679d7bc3ffc321da28dde6d0` |
| `meta.json` | 1,104 | `365a2432ff1ec88be912daad517e14927a462b81928e1ccbbe156af5a7ad365b` |
| `nano_q8_meta.h` | 6,408 | `8e34199a7440819656cd8ebd360e029e266842fd3c82159e12f32f1f2b3f20cb` |
| `vocab.json` | 876 | `1ffb85022d1eeaefc691295fb5cb1c44d0ddc5c96bafd976e0a2f82a28e86c1d` |

## License & Attribution

Teacher model `facebook/mms-tts-bdh` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "ꞌYị komokenzị e ogụnɨ́ sɨmɨ Beteléme" --voice bdh-nano`.
