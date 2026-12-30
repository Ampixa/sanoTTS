# mms-hub-nano (Huambisa, 105,517 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Huambisa** (`hub`), distilled from `facebook/mms-tts-hub` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,000 | `08aee41a604f308d7deee0c3f87cb054cd10fc1db085f69850ecea1dc695da23` |
| `meta.json` | 1,104 | `c46862fe25513740819070e1cd75e17fafe1e660ae4f69f6d22249b5dd486b6f` |
| `nano_q8_meta.h` | 6,405 | `5c95b30ae5791be000eeb2781ae44089561772ca2d28a27848e3507aedb8dc74` |
| `vocab.json` | 811 | `fe60e616dd72fccde2a2c93ada426e2837b429e8430e08059b488ff60708ee2d` |

## License & Attribution

Teacher model `facebook/mms-tts-hub` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Turasha Joséka Marían jukisha iwairin jureatsaigkika tsanigka kanarchauwaiti." --voice hub-nano`.
