# mms-hus-dialect_westernpotosino-nano (Huastec (Western Potosino), 106,257 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Huastec (Western Potosino)** (`hus-dialect_westernpotosino`), distilled from `facebook/mms-tts-hus-dialect_westernpotosino` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,960 | `5419e6b6c7cf28f7e6d1ccfaccd63f262e6bad958ada7aac401e9ef1474d446e` |
| `meta.json` | 1,152 | `3db5b5379a14eff9565579d15452930aad8d547101e237593f14ce8ff31e6ad3` |
| `nano_q8_meta.h` | 6,409 | `e946c998eb93117882d6d57485256394dd351c4f864f76abc0eb738e579d5dcb` |
| `vocab.json` | 990 | `b4c9b00195ec336210e706c75b712cb15b4b84e1c4264b4afd575dcbffb5461c` |

## License & Attribution

Teacher model `facebook/mms-tts-hus-dialect_westernpotosino` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Tejwa tam u yáwl u'knal madhab ani tam in t'ajal an kidhabtalab yab alwa'." --voice hus-westernpotosino-nano`.
