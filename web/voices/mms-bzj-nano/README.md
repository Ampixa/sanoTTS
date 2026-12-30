# mms-bzj-nano (Belize Kriol English, 105,073 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Belize Kriol English** (`bzj`), distilled from `facebook/mms-tts-bzj` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,224 | `71719ea3bd0cfe8d8962ccd3fc9d189d881acd4ac9f90eb22f75a99b38092c7d` |
| `meta.json` | 1,104 | `b1d571a8b0861a5c78491056c7f75601a5030b0073db1f38bdb11669c5dfe01b` |
| `nano_q8_meta.h` | 6,401 | `659e11a1b839ab2270bb72e219bc4eb8f5c4abe91d3b8b2e79a2ac55085ff7ca` |
| `vocab.json` | 729 | `6200ec509c4b84d943ce59069f76f8aca7fad2e9d95b439c609278f44aea0eea` |

## License & Attribution

Teacher model `facebook/mms-tts-bzj` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "It haz bin brawt 2 owr attenshun dat teh videoh haz a sekrit ending!" --voice bzj-nano`.
