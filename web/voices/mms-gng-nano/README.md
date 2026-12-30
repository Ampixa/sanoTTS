# mms-gng-nano (Ngangam, 106,183 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Ngangam** (`gng`), distilled from `facebook/mms-tts-gng` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,656 | `3b68945bc25203a93f90793623dbf61edfaa5009d0fb53e2c946ff5efd82d741` |
| `meta.json` | 1,104 | `1360430df1a6c544e05ea437278145ba3ea7d60529f1c9edf156b7a7d69f47dc` |
| `nano_q8_meta.h` | 6,409 | `14c42e41bee852c0ddea03c0cc2c4c14cfb0c1349ed4717f013e741344ae9c64` |
| `vocab.json` | 940 | `b7dd6d0a7b4109cf3eb6ca59a0c351383c4e7c826d410eee9b3da7424f1e7173` |

## License & Attribution

Teacher model `facebook/mms-tts-gng` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ti li tien ma bo fiiba wà tongreh tigbɛnɛnt ki gbiekeh ki kpaabe ibenwiɛn nnɔ la cuo tɛ" --voice gng-nano`.
