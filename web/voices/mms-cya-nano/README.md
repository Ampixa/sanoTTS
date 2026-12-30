# mms-cya-nano (Nopala Chatino, 105,665 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Nopala Chatino** (`cya`), distilled from `facebook/mms-tts-cya` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,592 | `2753ea7522d67ed318872179c30aad334618f2ff8dde194e6c7096ea2ffaf99b` |
| `meta.json` | 1,104 | `8b27cd555605c0057d8d09e2adafd168e2470af7395c41140ccc5dac7c23e62d` |
| `nano_q8_meta.h` | 6,405 | `7446fd4ddcbe392ba83f17495fe0512a8d1032d8e58353e3becedaa877a40b98` |
| `vocab.json` | 840 | `fbe6b0e4de01d152207e744435eaf54d0c54ccb9827f0154405bf132bc51734d` |

## License & Attribution

Teacher model `facebook/mms-tts-cya` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Lo' ñi a tca ljuin que na 'in quiya' na: A sca cha' 'ni 'ñan lo'o." --voice cya-nano`.
