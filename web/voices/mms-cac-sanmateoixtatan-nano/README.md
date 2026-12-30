# mms-cac-dialect_sanmateoixtatan-nano (Chuj (San Mateo Ixtatan), 106,183 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Chuj (San Mateo Ixtatan)** (`cac-dialect_sanmateoixtatan`), distilled from `facebook/mms-tts-cac-dialect_sanmateoixtatan` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,656 | `d524c56c1dd7f602dfb280e671967bf67712277413f707d494c3b83fdeb00641` |
| `meta.json` | 1,152 | `75fe62d80b30d3a9b3e83eedf29afb2e11c1747dfcf375eec50b27ac56958657` |
| `nano_q8_meta.h` | 6,409 | `14c42e41bee852c0ddea03c0cc2c4c14cfb0c1349ed4717f013e741344ae9c64` |
| `vocab.json` | 976 | `92ee28f97cc77ac28be3f27a1c4808d5fceb3f245ce784ae5b6c61c6cb952a41` |

## License & Attribution

Teacher model `facebook/mms-tts-cac-dialect_sanmateoixtatan` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "13 Yujto a Dios Syal Yuj Smasanil, max scha yab' comon lolonel syal eb'." --voice cac-sanmateoixtatan-nano`.
