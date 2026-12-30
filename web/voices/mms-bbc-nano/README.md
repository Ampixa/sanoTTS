# mms-bbc-nano (Batak Toba, 105,073 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Batak Toba** (`bbc`), distilled from `facebook/mms-tts-bbc` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,224 | `7130a9b86754eda25e4b50f336dc9c8869f704b34d732d76c7b3b78ba7127a85` |
| `meta.json` | 1,104 | `e036aef54b338075553c97edd2e6277e961ae9dd75c1dbc6efc2363223ed3d7e` |
| `nano_q8_meta.h` | 6,401 | `659e11a1b839ab2270bb72e219bc4eb8f5c4abe91d3b8b2e79a2ac55085ff7ca` |
| `vocab.json` | 730 | `883a6349b809245dcfa706a4e8db2c0905c3a69b89c73a5e29f4b22ed7032642` |

## License & Attribution

Teacher model `facebook/mms-tts-bbc` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Parsaurangan dope nian sae hira naung matua." --voice bbc-nano`.
