# mms-bbb-nano (Barai, 104,555 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Barai** (`bbb`), distilled from `facebook/mms-tts-bbb` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 178,144 | `71d62106f5a46bc6e0d3d60fb177ab0f414884a6ab814bde09de052a340e01a3` |
| `meta.json` | 1,104 | `aef1290773abdd69d84278ecb9abb1fb1553ebbfe296a2cd4bf8a9f93229e20d` |
| `nano_q8_meta.h` | 6,401 | `17b4d7ed26ef3aab04aa065c874dbb48867b56533bca776c09f6371d2999555c` |
| `vocab.json` | 636 | `5830ac0de2f814bbabe06ab8e573c66c35cc1b50a3bac1f09128454c40b480e4` |

## License & Attribution

Teacher model `facebook/mms-tts-bbb` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ijadufuo no vua fuone abena e boeje kuarianoekinu ro ja kuariave." --voice bbb-nano`.
