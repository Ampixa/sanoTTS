# mms-cle-nano (Lealao Chinantec, 106,183 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Lealao Chinantec** (`cle`), distilled from `facebook/mms-tts-cle` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,656 | `c0cee9f14008c00b6a1db844455acc625c5920efa2c2b7d97088a0ba035da0c4` |
| `meta.json` | 1,104 | `162ca3e2e37785704e01129fee88a9f4e33929e8c9df38688046a95d91702cfd` |
| `nano_q8_meta.h` | 6,409 | `14c42e41bee852c0ddea03c0cc2c4c14cfb0c1349ed4717f013e741344ae9c64` |
| `vocab.json` | 933 | `f3feb010fe2089d260f9000d96087658d58d44a20594c3f750bb95af66284119` |

## License & Attribution

Teacher model `facebook/mms-tts-cle` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "1 Dxa² mɨ²ja̱³ gá⁴laá⁴ rey Herodes ja̱³ mɨ³caayh³² diáh⁴ hi³ ca³dsa³taáy³ chiáh² Jesús ja̱³." --voice cle-nano`.
