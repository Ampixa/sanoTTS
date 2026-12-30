# mms-atb-nano (Zaiwa, 106,627 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Zaiwa** (`atb`), distilled from `facebook/mms-tts-atb` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 186,432 | `f89f9217be2473e57aca828b8cc8f9443e26edf32d32cdbd5279a6376ea01294` |
| `meta.json` | 1,104 | `ca0bf94aec5f86fda9a5f025c98c67b9515508df54c981b53a488c1895b5ca51` |
| `nano_q8_meta.h` | 6,409 | `d85eb4928b7566771b7ea29750ed42c1f70680a4ea37dd3eca577d707666f2ed` |
| `vocab.json` | 1,017 | `9d9438526eaefa1b07bbd76328811a9428b34ea07dc69252f109bf9b9572a5d4` |

## License & Attribution

Teacher model `facebook/mms-tts-atb` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Haunyi mai je laso zo wui pung chung hi lo e ngvut le ga." --voice atb-nano`.
