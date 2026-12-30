# mms-emp-nano (Northern Emberá, 107,145 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Northern Emberá** (`emp`), distilled from `facebook/mms-tts-emp` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 188,512 | `2f82c9d646a498e040a3b3f593e8b299b89022af77d1c0c369157012f91b12f7` |
| `meta.json` | 1,104 | `50e0257626b4e1eae0ef336c5b9edea05d72c8d85d4686e644ec66b1667416da` |
| `nano_q8_meta.h` | 6,409 | `5cb64c571a24b78fecda0eecc1832084da5b46c01c6e9ccdf3ad6eaddf19a06e` |
| `vocab.json` | 1,111 | `8a3381f9a2af65a2f60a092048d7fbe9f8a7455f04b0f74579d985e9dd6dfdd4` |

## License & Attribution

Teacher model `facebook/mms-tts-emp` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Mãwãnacarea dewara nezocarãda zocãrã diabuesia." --voice emp-nano`.
