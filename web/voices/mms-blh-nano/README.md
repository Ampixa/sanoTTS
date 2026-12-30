# mms-blh-nano (Kuwaa, 106,257 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kuwaa** (`blh`), distilled from `facebook/mms-tts-blh` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,960 | `25d9ce52e2d3ae1c26aedec92704a299d00db1152467169f88d8fa72878cb061` |
| `meta.json` | 1,104 | `752900391d76e10bacc4f67c42927ce45ec6bef8632070017c99cf4df14ec3a3` |
| `nano_q8_meta.h` | 6,409 | `e946c998eb93117882d6d57485256394dd351c4f864f76abc0eb738e579d5dcb` |
| `vocab.json` | 957 | `8d70de9669d2e8f58feaf1d8906804a559e675702d8d04c5f4ab3873511939f2` |

## License & Attribution

Teacher model `facebook/mms-tts-blh` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Dɔ̀ɔ̀ Jisɛ̀ júwadí jijíɔ̀ wɔ bawo wɔ̀, wɔ ti dɔ̀ɔ̀ dè wɔ bɛ̀." --voice blh-nano`.
