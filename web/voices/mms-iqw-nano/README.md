# mms-iqw-nano (Ikwo, 106,331 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Ikwo** (`iqw`), distilled from `facebook/mms-tts-iqw` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,248 | `f8e847d234b90440d645c56eecc770e135c0cb976f84cbe47c3c67d442c9aed2` |
| `meta.json` | 1,104 | `ee5e2cbc30412391c90becce07f60430daa3cd157500960e67a85e9e498ae47c` |
| `nano_q8_meta.h` | 6,409 | `d701dba32fbb1262204208a0459c8cb2b82a343129d8772755a6a11765b357c7` |
| `vocab.json` | 969 | `520765c277a13f5c4156393f865d02b3757e27b89142749fa15190a31ba4f083` |

## License & Attribution

Teacher model `facebook/mms-tts-iqw` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ume Nchileke eruphelephu l'eli mini ono ẹge ono." --voice iqw-nano`.
