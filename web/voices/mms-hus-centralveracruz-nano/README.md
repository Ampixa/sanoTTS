# mms-hus-dialect_centralveracruz-nano (Huastec (Central Veracruz), 105,147 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Huastec (Central Veracruz)** (`hus-dialect_centralveracruz`), distilled from `facebook/mms-tts-hus-dialect_centralveracruz` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `ce63d28f52bfe4ac7cab171025e99581eca6247a2f61af98dfc53064b751f8fe` |
| `meta.json` | 1,152 | `37f80afca52ad418b5ffc9325501ebcefccfda8d8a4de60c1fd1cd29e6bd3234` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 794 | `36635f65706f2e496e1dcd207e7a793cb084e8652fc739f838307487def7085e` |

## License & Attribution

Teacher model `facebook/mms-tts-hus-dialect_centralveracruz` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "No tiene la intención de ofrecer prescripciones médicas." --voice hus-centralveracruz-nano`.
