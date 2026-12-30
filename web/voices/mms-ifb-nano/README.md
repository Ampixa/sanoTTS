# mms-ifb-nano (Batad Ifugao, 105,147 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Batad Ifugao** (`ifb`), distilled from `facebook/mms-tts-ifb` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `b7556cffe9ac75bed3c71844620191f0ee7fc7ccaa3d4d5007cc2cfb578466ec` |
| `meta.json` | 1,104 | `67b201c12bd9f740a15b9ff0d7a91af6c5545462e00008193de6c5f6d454cc4d` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 740 | `c40e4eb29bd0d1089e9d57cee7b8650e600acc2e9d6a79ba4fe5029e1990b435` |

## License & Attribution

Teacher model `facebook/mms-tts-ifb` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ya maphod hi unmu idat di mahapuldah nan punle'le'danda ti diday puntamuon Apo Dios." --voice ifb-nano`.
