# mms-gux-nano (Gourmanchéma, 104,925 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Gourmanchéma** (`gux`), distilled from `facebook/mms-tts-gux` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,632 | `9011b794bd3651052f15829f5d0172bd9da3fda7c223c72846388dbf867034e8` |
| `meta.json` | 1,104 | `e27ee73fd6afd2eeedabda87677933a58ba2c494e2be8ce8ad31cefe22b9591b` |
| `nano_q8_meta.h` | 6,401 | `537a8399f8846ea8155f2c0f9f485efb7cf0d12e5e1587075c57b2228b1a5563` |
| `vocab.json` | 703 | `3bcbbe568cd71e6e02b21e619ed66c7a5ac0bf990c05806a5d6e9817f5fd76e0` |

## License & Attribution

Teacher model `facebook/mms-tts-gux` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Li ŋanbili leni mi yanduanma n yaa pugidi yipo boncianla." --voice gux-nano`.
