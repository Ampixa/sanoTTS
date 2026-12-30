# mms-gbo-nano (Northern Grebo, 106,257 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Northern Grebo** (`gbo`), distilled from `facebook/mms-tts-gbo` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,960 | `ac31b24223b92f983524dc19d1e73fe2b40351491bbe23f4fb4ebcebb4d42f6a` |
| `meta.json` | 1,104 | `491bebabdfb1dd99bb12d2c79029323fdc3bf78f5b33546cb830535e428afd3f` |
| `nano_q8_meta.h` | 6,409 | `e946c998eb93117882d6d57485256394dd351c4f864f76abc0eb738e579d5dcb` |
| `vocab.json` | 955 | `08aca3451fbabcd03c2838e62d8ed5bfc52768335a0e627a5ac858f549aa3acc` |

## License & Attribution

Teacher model `facebook/mms-tts-gbo` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ɔɔ be wǒa kòkǒwɛ̀ɛ be plě ɔɔ wun wǒa sàa wun." --voice gbo-nano`.
