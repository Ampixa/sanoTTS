# mms-dtp-nano (Kadazan Dusun, 105,295 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kadazan Dusun** (`dtp`), distilled from `facebook/mms-tts-dtp` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,104 | `99287b0de5332b0a74d075cb1c99d7e0d91ea1be5802e8907c65717c01a12a5f` |
| `meta.json` | 1,104 | `d9aeee41d54a8955ac8e28335005ddf7950dc2ffe444d6056579573f32677028` |
| `nano_q8_meta.h` | 6,405 | `22b7beefba1522be7e7ac6e053ef7a2d0db4fb73dd1b11395424d9750f137da9` |
| `vocab.json` | 768 | `4b0773d70eb8f0668909cad918fef4e180a96160fd84c2f4243bcbad7e29be77` |

## License & Attribution

Teacher model `facebook/mms-tts-dtp` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Minaganu ikoi do iso oh timpu do minamanau doid iso kampung ponguranan kg." --voice dtp-nano`.
