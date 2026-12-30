# mms-kbp-nano (Kabiyè, 106,109 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kabiyè** (`kbp`), distilled from `facebook/mms-tts-kbp` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,368 | `c0572b52c36f82fd9a8bcd8d829745f2cd6763fffcc6b1e8871859b48fe503e4` |
| `meta.json` | 1,104 | `b4be3cfd4b59448b56dae8a2c25c1eb1078bc72b26f56ef3428d9b5406bab6f9` |
| `nano_q8_meta.h` | 6,409 | `6c4c414d35d7dab78a0c6d8dca53a302420bddfe0f2380b48cb3d9382cc4fe7e` |
| `vocab.json` | 926 | `f9113e375b8f4036ef5aae97dc7125657b9aa9b8138e9583c456a5bcf60f09be` |

## License & Attribution

Teacher model `facebook/mms-tts-kbp` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "TIITI 1:99Pʋwɛɛ se ɛ́ɖɔ́kɩ tɔm kɩbandʋ ndʋ́ ɖɩwɩlɩɣ yɔ nesi naalɛ kpam." --voice kbp-nano`.
