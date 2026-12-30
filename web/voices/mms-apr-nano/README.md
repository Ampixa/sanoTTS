# mms-apr-nano (Arop-Lokep, 105,221 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Arop-Lokep** (`apr`), distilled from `facebook/mms-tts-apr` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,816 | `2a104ef5383dd98b63f62af97041d4ed535dd9e55939ac4908452dffa9fa6da9` |
| `meta.json` | 1,104 | `f0ec7810a0ba0cb8088cd64253f333d57b9fb530b385d543e0feff988ed0824e` |
| `nano_q8_meta.h` | 6,404 | `fb534e58df766277870e45c51aec76ff14c14e43db3755a27215f19d6f80e947` |
| `vocab.json` | 753 | `ef196c1cf62fe86045dee9f9867be873e706d58c0c8445fee5944084a6f04ea2` |

## License & Attribution

Teacher model `facebook/mms-tts-apr` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Rau Yo Paulu Iwode Pang Di Korin I, In Ru Ki" --voice apr-nano`.
