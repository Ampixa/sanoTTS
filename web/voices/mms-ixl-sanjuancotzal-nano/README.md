# mms-ixl-dialect_sanjuancotzal-nano (Ixil (San Juan Cotzal), 106,035 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Ixil (San Juan Cotzal)** (`ixl-dialect_sanjuancotzal`), distilled from `facebook/mms-tts-ixl-dialect_sanjuancotzal` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,064 | `0a49b07db8d5a0e27c3f4583599a66dc9a258341a35122c1eb80088ded8d1892` |
| `meta.json` | 1,148 | `6223035eb87f68c3baaaa2451d27c2297548a16408c9cef57cfdf843782d02dc` |
| `nano_q8_meta.h` | 6,409 | `53eb5364a99468a59daef060ec53c6dce3295c2dbfdd1499411df08f4edad0be` |
| `vocab.json` | 945 | `16651c0a62e1450dd792bc594eeacee8ca76ee5cf28149082dbba1491b25dacd` |

## License & Attribution

Teacher model `facebook/mms-tts-ixl-dialect_sanjuancotzal` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "7 As ye'lik chit me'al ik'aol cha'ma, tan ye'l u Elisabet nik talane'." --voice ixl-sanjuancotzal-nano`.
