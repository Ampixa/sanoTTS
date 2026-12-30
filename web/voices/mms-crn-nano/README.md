# mms-crn-nano (El Nayar Cora, 105,665 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **El Nayar Cora** (`crn`), distilled from `facebook/mms-tts-crn` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,592 | `cfce03b4c65f228dcc227de7c6bc6f058f10f22264edb954fc07dd8579f534cd` |
| `meta.json` | 1,104 | `cd95470d3e67a529badc5e6bf38f9e1e479d15f396521b374c52c73ce5364b2b` |
| `nano_q8_meta.h` | 6,405 | `7446fd4ddcbe392ba83f17495fe0512a8d1032d8e58353e3becedaa877a40b98` |
| `vocab.json` | 840 | `90b965017fa84686066f198bedc3e051abda93ba446c2f0b14832d03a58bab85` |

## License & Attribution

Teacher model `facebook/mms-tts-crn` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "A'ɨ́ɨ pu ajta huatajé a'ɨ́jna ɨ́ juutzeájra'an ɨ́ Simón." --voice crn-nano`.
