# mms-coe-nano (Koreguaje, 106,035 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Koreguaje** (`coe`), distilled from `facebook/mms-tts-coe` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,064 | `92d3f3390575b9decae93835ef852307ef560b04f417b83d4accaa05cc4dd337` |
| `meta.json` | 1,104 | `12777e1d1ed9bd1dd0f8a6090fc91506d24d236dd72edd013cd7d9aa40e0097e` |
| `nano_q8_meta.h` | 6,409 | `53eb5364a99468a59daef060ec53c6dce3295c2dbfdd1499411df08f4edad0be` |
| `vocab.json` | 912 | `6a23be5cb7a7096c34d56301a80f370aeb1c66b15476325e05685b5bd5c25970` |

## License & Attribution

Teacher model `facebook/mms-tts-coe` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Repa tochasi'ere ñani masijanaa'me mʉsanʉkona." --voice coe-nano`.
