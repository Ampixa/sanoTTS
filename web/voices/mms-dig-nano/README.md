# mms-dig-nano (Digo, 105,295 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Digo** (`dig`), distilled from `facebook/mms-tts-dig` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,104 | `ab4af715d07ec36b019b45904c22694d1f90d89b16648300e3d88e9445f4a2cc` |
| `meta.json` | 1,104 | `b1a722af0c315bd14197da4c897b8ed661099538f7309931b5d80a1dafae2560` |
| `nano_q8_meta.h` | 6,405 | `22b7beefba1522be7e7ac6e053ef7a2d0db4fb73dd1b11395424d9750f137da9` |
| `vocab.json` | 768 | `159be307203c2440b8ec06ee96cf068edf7fceed981f2c00e4057b395df444f8` |

## License & Attribution

Teacher model `facebook/mms-tts-dig` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Kula Daudi hadi Ayahudi kuhalwa kuphiya Babeli ni vivyazi kumi na vine." --voice dig-nano`.
