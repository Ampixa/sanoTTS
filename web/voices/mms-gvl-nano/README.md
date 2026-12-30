# mms-gvl-nano (Gulay, 106,849 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Gulay** (`gvl`), distilled from `facebook/mms-tts-gvl` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 187,328 | `34d915cba47a800f5381b3b257279b16518d580b38cfcfa769474587480055ab` |
| `meta.json` | 1,104 | `05b865f37967f98df3eb4084209a3de14393f7b9be7683be43d9d8ee183154c9` |
| `nano_q8_meta.h` | 6,409 | `675ffdda45c5b245fa3d27a81af9a6104af6c6a455c175ebd33b2c58e8ce94f9` |
| `vocab.json` | 1,064 | `9e6d75859f42d6d5bdab9252eb341dd044124442b51f741d8dae11f48b99cd69` |

## License & Attribution

Teacher model `facebook/mms-tts-gvl` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Nè girkoje le de in ra Nube’t ke njè kade de kebe ke kige." --voice gvl-nano`.
