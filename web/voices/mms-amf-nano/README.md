# mms-amf-nano (Hamer-Banna, 104,999 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Hamer-Banna** (`amf`), distilled from `facebook/mms-tts-amf` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,920 | `ef97341945ebd65a9bf2999fa4b47c17a623f620d1d972938db778ff6ab33e59` |
| `meta.json` | 1,104 | `e8fa6b73394aafe781f7acae8ce9bac955b85b197cb567ace0ae153aea913282` |
| `nano_q8_meta.h` | 6,401 | `ea752ff2e84877289aa461733dc0e33ec9771814cfabee407ebc87ad43d4658e` |
| `vocab.json` | 714 | `c01a621c3d7e869230e2c78db21eac501df9898f7526c31c0373ce5b93c78dea` |

## License & Attribution

Teacher model `facebook/mms-tts-amf` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Kalaa wonin maatayno Barjo Imbaabee Naasa kintea Yesus Kiristoosbesanane." --voice amf-nano`.
