# mms-guc-nano (Wayuu, 106,257 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Wayuu** (`guc`), distilled from `facebook/mms-tts-guc` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,960 | `3cb70da5561cfbcf1a829b0b2b10adffda070750892630eb22dbc0325718b002` |
| `meta.json` | 1,104 | `48e023cb0c74190970767e439a3c43f96acb82c1d7403c6b95e558448bbe4401` |
| `nano_q8_meta.h` | 6,409 | `e946c998eb93117882d6d57485256394dd351c4f864f76abc0eb738e579d5dcb` |
| `vocab.json` | 944 | `a916584d57954690ba80d2786778ccef46280649a7458b7c6384fcb5eb1325ec` |

## License & Attribution

Teacher model `facebook/mms-tts-guc` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Washatüin nukuwaʼipa Jesucristo otta kojutsü wamüin anoujüshii wamünüin." --voice guc-nano`.
