# mms-bjz-nano (Baruga, 106,405 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Baruga** (`bjz`), distilled from `facebook/mms-tts-bjz` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,552 | `f974dbcbaa8348645ddd8cdac26074398eaa5e7ada207b2b99601c70636e6fb0` |
| `meta.json` | 1,104 | `efc3b0137b87099d027d77f037a0276b905b851cb04392f95b95a06f9ad0b50c` |
| `nano_q8_meta.h` | 6,409 | `54d61ef714537d9697b7b8dac140a6f6c1dccfab4c86d165a201cc973dd6a015` |
| `vocab.json` | 971 | `4dc6ce193c3cf05d0f01d67bdc48bc9b736874597a8ebb3088b811db21b4b978` |

## License & Attribution

Teacher model `facebook/mms-tts-bjz` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Númane enembo oruaruabe eto-bato karajeva mangosa vitia aghago desaita rousue." --voice bjz-nano`.
