# mms-crh-nano (Crimean Tatar, 106,183 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Crimean Tatar** (`crh`), distilled from `facebook/mms-tts-crh` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,656 | `41f41134326f3cb5d85314796673a91449e8b74b1cd5c252b7c943c87739cdf5` |
| `meta.json` | 1,104 | `7cd2e446ab37a9d1f931c036d49b02fae0883d96e9a628cfaf5df5c93a85ea3f` |
| `nano_q8_meta.h` | 6,409 | `14c42e41bee852c0ddea03c0cc2c4c14cfb0c1349ed4717f013e741344ae9c64` |
| `vocab.json` | 956 | `f36de09f2c3e00e6fe55fa9831dd7db84683a66f4bb9b686fd43e385143311af` |

## License & Attribution

Teacher model `facebook/mms-tts-crh` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Даа якъында адлие назирлигинден бу къанун лейхасы боюнджа мектюп алдым." --voice crh-nano`.
