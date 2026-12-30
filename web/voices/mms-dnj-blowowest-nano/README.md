# mms-dnj-dialect_blowowest-nano (Dan (Blowo West), 105,295 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Dan (Blowo West)** (`dnj-dialect_blowowest`), distilled from `facebook/mms-tts-dnj-dialect_blowowest` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,104 | `7ed3cbcc96a751cd4c3935dfc1bcb00ab1bfbfbb1d170ac72f4ad87f63ad110c` |
| `meta.json` | 1,140 | `3a5f0279e320d196a792e76336f2e0344229cd0763b785e35eb8afea201858b0` |
| `nano_q8_meta.h` | 6,405 | `22b7beefba1522be7e7ac6e053ef7a2d0db4fb73dd1b11395424d9750f137da9` |
| `vocab.json` | 811 | `46ce83183f6e822d6356788f869f9ce71689b927b1e22f482006ba11576e4d69` |

## License & Attribution

Teacher model `facebook/mms-tts-dnj-dialect_blowowest` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Bhii 'kpongtaadhɛ 'dhiötoyi ꞊ya yö ꞊klöö'." --voice dnj-blowowest-nano`.
