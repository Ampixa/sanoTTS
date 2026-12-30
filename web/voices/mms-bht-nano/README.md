# mms-bht-nano (Bhattiyali, 107,885 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Bhattiyali** (`bht`), distilled from `facebook/mms-tts-bht` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 191,472 | `360bf83228f7ecc250abb4d8516667fdc549a278cce122bba8d577747d2ed7a9` |
| `meta.json` | 1,104 | `1c723e55334b0471dec9cac26f475190688d7578b54d16bdf51f42cac30fef98` |
| `nano_q8_meta.h` | 6,412 | `aecc50ddb3985bbb46a07c56ab7d83b6b7368f66d41c0a1ec1b6cdf10c6857ad` |
| `vocab.json` | 1,337 | `d3bdab558b3e25ce261b96f1b55324f7d30bbb1e74ddc7838c614e21c6fb2871` |

## License & Attribution

Teacher model `facebook/mms-tts-bht` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "करी बाबेल पुजाणे दे बकते ला लेईकरी मसीह दीकर चौदा पीढ़ियां होईयां।" --voice bht-nano`.
