# mms-agr-nano (Aguaruna, 105,739 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Aguaruna** (`agr`), distilled from `facebook/mms-tts-agr` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,880 | `bd951e8b4716254b7bcaa756eadc0b0c20cac587563f0e8465fd99a97d3240f7` |
| `meta.json` | 1,104 | `a9fbddf03bfc0c27c0f53ce570c7aadf0677039484a31ca4c1dd0b4107e08a79` |
| `nano_q8_meta.h` | 6,407 | `be3499ca55dd556f1a8df7c77246cb945bd41dfe4e86292ae206ed570d948772` |
| `vocab.json` | 852 | `5a09ce88fbddb0931e620ddd94352aa36d6f5d81e670f3eca7f3612250af84ef` |

## License & Attribution

Teacher model `facebook/mms-tts-agr` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Nuigtush Apajuí jutiin wají sujabaunashkam jukichagtinai." --voice agr-nano`.
