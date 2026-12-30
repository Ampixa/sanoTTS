# mms-kca-nano (Khanty, 106,331 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Khanty** (`kca`), distilled from `facebook/mms-tts-kca` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,248 | `340e7383ab6db54d4107d4d801ad8f18a241e513cebee18839b5d723a8b2e509` |
| `meta.json` | 1,104 | `818bd33a84927fcecc31cbf9c657833f5149b9980bad7bf9a790646879ac7921` |
| `nano_q8_meta.h` | 6,409 | `d701dba32fbb1262204208a0459c8cb2b82a343129d8772755a6a11765b357c7` |
| `vocab.json` | 991 | `5caf8f0e74fde366fb1902bc5efc439043488f49835aefacfc2fa6fee85884c6` |

## License & Attribution

Teacher model `facebook/mms-tts-kca` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "ЙИСАТ УLА, АРТНАТ УLА, ХАНТЫ МИРЭВ НУПТАH ЯСАH!" --voice kca-nano`.
