# mms-blz-nano (Balantak, 104,999 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Balantak** (`blz`), distilled from `facebook/mms-tts-blz` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,920 | `b12ccb1108fc93bf80dc0f265d49ae08ad33b010a93f7490538a1df6eea7dec0` |
| `meta.json` | 1,104 | `6e790b24e36238efb9dcd9ca8d577c33f6d49fad6e3b9c47167e652284f350aa` |
| `nano_q8_meta.h` | 6,401 | `ea752ff2e84877289aa461733dc0e33ec9771814cfabee407ebc87ad43d4658e` |
| `vocab.json` | 716 | `b1f9ec7d6bc0ef42ad037fb41b883474f2e07895fb8c559cc447b2993713ba2a` |

## License & Attribution

Teacher model `facebook/mms-tts-blz` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Alia sian mangangga'i sa'angu'po anak morio'." --voice blz-nano`.
