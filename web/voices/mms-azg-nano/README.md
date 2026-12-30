# mms-azg-nano (San Pedro Amuzgos Amuzgo, 105,813 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **San Pedro Amuzgos Amuzgo** (`azg`), distilled from `facebook/mms-tts-azg` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,184 | `0fd7aa91f017b7f7fa6b130c1630cb1abedee290a8f5c6315a6b4277b1cfadd3` |
| `meta.json` | 1,104 | `a6e9ea4dcc56650221af335e1b37dd4fe1e24433f8c7e03e49433de7bcd54a93` |
| `nano_q8_meta.h` | 6,408 | `8e34199a7440819656cd8ebd360e029e266842fd3c82159e12f32f1f2b3f20cb` |
| `vocab.json` | 869 | `5a2ea761ecb88d0be60a5ff26679e62ec66bf2413b22e10e56f0c2a2f57e9535` |

## License & Attribution

Teacher model `facebook/mms-tts-azg` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Condui jon tsjan David na jndyocahan' ndo' mantyi ntyja 'naan' Abraham." --voice azg-nano`.
