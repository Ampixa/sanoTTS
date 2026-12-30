# mms-bfz-nano (Mahasu Pahari, 107,589 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Mahasu Pahari** (`bfz`), distilled from `facebook/mms-tts-bfz` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 190,288 | `1ebb0de41f47545df8808390a318e4e27d087a3410e3d2d6ed609c8adabd868a` |
| `meta.json` | 1,104 | `1269ed9e648152622b8061f61c65ae492d41ca51dd7b2081ea482b3e35aad323` |
| `nano_q8_meta.h` | 6,412 | `d12968cff928fb060501aae197cb129e66bd57ac74a6fd4546ffa4a6024bf31f` |
| `vocab.json` | 1,285 | `bd6a0d357c7dfa820642b46a855bdc4a29c12afa8927d6433be5b16ad3178fc8` |

## License & Attribution

Teacher model `facebook/mms-tts-bfz` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "ये यीशु मसीह रे पुर्वजा रे नाओं ए जो राजा दाऊद और अब्राहमो रे वंशो रे थे।" --voice bfz-nano`.
