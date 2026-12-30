# mms-cpu-nano (Pichis Ashéninka, 106,183 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Pichis Ashéninka** (`cpu`), distilled from `facebook/mms-tts-cpu` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,656 | `df56bf2f789d984106e640d177653d52d0a98aaaa1c35f8a69f1fbdada533f42` |
| `meta.json` | 1,104 | `4cdd62fd344e3206ed0a24abf2258c7008119e4bf094807bca790edd5d3c83fb` |
| `nano_q8_meta.h` | 6,409 | `14c42e41bee852c0ddea03c0cc2c4c14cfb0c1349ed4717f013e741344ae9c64` |
| `vocab.json` | 928 | `15968e05985c9d3053fa647b6cefedc4d67a895875aa8542d2bdea12ba3855d0` |

## License & Attribution

Teacher model `facebook/mms-tts-cpu` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Jatake irovayirityaari pashine otomiite iroka tsinane." --voice cpu-nano`.
