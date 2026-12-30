# mms-gkn-nano (Gokana, 106,997 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Gokana** (`gkn`), distilled from `facebook/mms-tts-gkn` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 187,920 | `8fa84b46c3d4400637bceb8edf11e5c2aaf188ccc4212b404ecc605e07919c20` |
| `meta.json` | 1,104 | `b6797814143ae2d28965304a4d6ce660a610635206724334cf8476945904f246` |
| `nano_q8_meta.h` | 6,409 | `836c03e54dd6c519b9c9144eae085c6cfc450443e21f564e14de869f7f4be7f7` |
| `vocab.json` | 1,101 | `12fffe95dc746b8327f2bf1f4c20c2e372459b8e1d77960c512db1fad29fb32b` |

## License & Attribution

Teacher model `facebook/mms-tts-gkn` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Sõò kọ̀láá nu e a dã́ ní e a é kọ́ é, vaá à é kọ́ nu e a gé dú sĩ́ nèi." --voice gkn-nano`.
