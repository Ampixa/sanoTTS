# mms-ixl-dialect_santamarianebaj-nano (Ixil (Santa Maria Nebaj), 106,035 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Ixil (Santa Maria Nebaj)** (`ixl-dialect_santamarianebaj`), distilled from `facebook/mms-tts-ixl-dialect_santamarianebaj` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,064 | `6b9b8282b6b4e9e45eb4ec8de2b4342711a2dbc172ca8001ffe2b3dc7104288c` |
| `meta.json` | 1,152 | `40413c36f9f719814a296937abeebab32924c3bd4452f6445156b4ce909a3e1e` |
| `nano_q8_meta.h` | 6,409 | `53eb5364a99468a59daef060ec53c6dce3295c2dbfdd1499411df08f4edad0be` |
| `vocab.json` | 954 | `b29ad4fed612d32a3526593d81a6bfbdc7ee53443142746ef1b57a262bbe47dd` |

## License & Attribution

Teacher model `facebook/mms-tts-ixl-dialect_santamarianebaj` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "As a' tzaanalkat u tixqele' xo'l unq'a tiaal u Aarón." --voice ixl-santamarianebaj-nano`.
