# mms-azj-script_cyrillic-nano (North Azerbaijani (Cyrillic), 105,665 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **North Azerbaijani (Cyrillic)** (`azj-script_cyrillic`), distilled from `facebook/mms-tts-azj-script_cyrillic` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,592 | `84e74a8d9c59ea1a35c2c6e49d3e9977921433c549ba2b9b404bbcda9fa06153` |
| `meta.json` | 1,136 | `8c2a3182688b4920a0daa410289408ecaa3679911895425fb2e5dd0f9bc951cb` |
| `nano_q8_meta.h` | 6,405 | `7446fd4ddcbe392ba83f17495fe0512a8d1032d8e58353e3becedaa877a40b98` |
| `vocab.json` | 894 | `6d9b23875cffb6275210402a354b10547cd7a2d44d66c1ac4fef92cd2b4d7f12` |

## License & Attribution

Teacher model `facebook/mms-tts-azj-script_cyrillic` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Полис Загаталада етираз аксијасына иҹазә вермир" --voice azj-cyrillic-nano`.
