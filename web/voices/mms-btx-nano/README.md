# mms-btx-nano (Batak Karo, 105,517 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Batak Karo** (`btx`), distilled from `facebook/mms-tts-btx` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,000 | `1e36b22e69a7c5c5aa813c9357364af03c7669f3ac278d4999a0e627dadb7d9a` |
| `meta.json` | 1,104 | `b4966abc5ac034d15c980fc14a35adc679e3ac779b0b1006cfea53b9abb73e0b` |
| `nano_q8_meta.h` | 6,405 | `5c95b30ae5791be000eeb2781ae44089561772ca2d28a27848e3507aedb8dc74` |
| `vocab.json` | 805 | `24d84d8dbbcf682788c27dc41d87ea22e027c2b7810b4d16d834bde582ff0ff1` |

## License & Attribution

Teacher model `facebook/mms-tts-btx` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "3 Jenari inangkihi Jesus sada uruk; i je kundul Ia ras ajar-ajarNa." --voice btx-nano`.
