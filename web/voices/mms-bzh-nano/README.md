# mms-bzh-nano (Mapos Buang, 105,961 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Mapos Buang** (`bzh`), distilled from `facebook/mms-tts-bzh` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,776 | `88251912d4b9b9a87939ec406f488c07db8bfcd7f1cea62ac3267e939b4f4ccc` |
| `meta.json` | 1,104 | `1c29b8f4e0b1321a458e81932ed3d231d76a83ba768e56ca3039cf8bc71af0f2` |
| `nano_q8_meta.h` | 6,409 | `fd2e98e69f8888e9995ac6a8b352e22d20f17fc38506361356819c784130ef34` |
| `vocab.json` | 890 | `073ddc91681d8bc0358a1c08733638d0088d0b64c4f5d1450f848356a1a4509d` |

## License & Attribution

Teacher model `facebook/mms-tts-bzh` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Yesu Luho Nikodemus Devengwënġ" --voice bzh-nano`.
