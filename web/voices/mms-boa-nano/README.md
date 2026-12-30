# mms-boa-nano (Bora, 106,257 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Bora** (`boa`), distilled from `facebook/mms-tts-boa` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,960 | `886a9bdb9dd4f4ef7fe7c93f58db8e77785c645f9d05e63b8a03bc02f2aaed1c` |
| `meta.json` | 1,104 | `5168bb265929dde1e6e068fa56a0e5a8d5a049af45ae16e68ea836f66b61162f` |
| `nano_q8_meta.h` | 6,409 | `e946c998eb93117882d6d57485256394dd351c4f864f76abc0eb738e579d5dcb` |
| `vocab.json` | 945 | `9fec83986d5ff1de46e8b278b1b07fab78f421accb3353317a17b4068444f7a9` |

## License & Attribution

Teacher model `facebook/mms-tts-boa` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Aaméhjáa téijyu caatúnú 30-neva mɨ́amúnaa maávyejúúlléíyonéhjɨ." --voice boa-nano`.
