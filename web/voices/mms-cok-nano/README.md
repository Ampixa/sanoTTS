# mms-cok-nano (Santa Teresa Cora, 105,665 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Santa Teresa Cora** (`cok`), distilled from `facebook/mms-tts-cok` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,592 | `eae6733fefd9c9d55f9d45b6a079963a998d5cf23b719e86587e3da212a288fa` |
| `meta.json` | 1,104 | `50a12fe7c891dffb745869ab6b368f8c0e895e025a1975af48e74e583e21126f` |
| `nano_q8_meta.h` | 6,405 | `7446fd4ddcbe392ba83f17495fe0512a8d1032d8e58353e3becedaa877a40b98` |
| `vocab.json` | 839 | `442d7f35e7b3486a36e4ac19bbc221ab523b71d12e20f81f009a9718b3ae79a0` |

## License & Attribution

Teacher model `facebook/mms-tts-cok` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Pablo pu jujapuá huatanyúj aꞌɨ́jcɨ jimi ɨ Félix" --voice cok-nano`.
