# mms-cjp-nano (Cabécar, 106,109 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Cabécar** (`cjp`), distilled from `facebook/mms-tts-cjp` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,368 | `5540da4e194d85249aafeb63850d22abb3efc094d5f21425f481d034e20437ad` |
| `meta.json` | 1,104 | `ac3b30d5cf02146bc493f7ae0f0a56d1e6ffda58eec37562dce236051ddaf593` |
| `nano_q8_meta.h` | 6,409 | `6c4c414d35d7dab78a0c6d8dca53a302420bddfe0f2380b48cb3d9382cc4fe7e` |
| `vocab.json` | 924 | `ae711355bcb455153f87232d7c228214d54b99e0f26098076b6981fe76701e0a` |

## License & Attribution

Teacher model `facebook/mms-tts-cjp` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "7 Iwa rä je ka ka̱wei dälätsäk kuna ktei blelewa̱ wao̱rte kja." --voice cjp-nano`.
