# mms-ixl-dialect_sangasparchajul-nano (Ixil (San Gaspar Chajul), 105,369 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Ixil (San Gaspar Chajul)** (`ixl-dialect_sangasparchajul`), distilled from `facebook/mms-tts-ixl-dialect_sangasparchajul` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,408 | `e359dc30810eafe00ffdb8cde4fd744057d9db43d4bcab1ce0fd6b878ad50fb5` |
| `meta.json` | 1,152 | `6fbf882cec235fd276a1b004ca195c6db7f0fd5f54fe2fbda2614e3cd4a3b455` |
| `nano_q8_meta.h` | 6,405 | `83f061f1df48ea6fbca9d7b513eab3f888f52b9ea927f4dc599852d06ba1cf8d` |
| `vocab.json` | 828 | `980d7d46079ff8b585af10384d255992dc930d4faac0af66473103a9e960e661` |

## License & Attribution

Teacher model `facebook/mms-tts-ixl-dialect_sangasparchajul` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "As jik chit la kunima ve't Aak techal la kukameb'e." --voice ixl-sangasparchajul-nano`.
