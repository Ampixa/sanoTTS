# mms-iba-nano (Iban, 105,073 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Iban** (`iba`), distilled from `facebook/mms-tts-iba` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,224 | `129d446a6f0d5bf0b050a061dd498daae7214ff35e80b77b9b2d8287f29bd3bb` |
| `meta.json` | 1,104 | `9a8b311b8bc988ffa4341dda9549823d4af64f5ad4c7cf3c20bf8d1fe3cae141` |
| `nano_q8_meta.h` | 6,401 | `659e11a1b839ab2270bb72e219bc4eb8f5c4abe91d3b8b2e79a2ac55085ff7ca` |
| `vocab.json` | 727 | `a9687e6c77360a4a3a432b70878b9af62d1e18d62edb13f255e6009f5d217544` |

## License & Attribution

Teacher model `facebook/mms-tts-iba` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Udah nya sakit meh Keling kenu, nadai utai ngemalat nya." --voice iba-nano`.
