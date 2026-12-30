# mms-gum-nano (Guambiano, 106,109 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Guambiano** (`gum`), distilled from `facebook/mms-tts-gum` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,368 | `de61893922b24a42e4e1508db1d7f4b936d0d547f993f77f67ba98c0288b6a1c` |
| `meta.json` | 1,104 | `39b46a495169b46c5fe16ddca53691042a42aad67286fdfc60b5fa2f74ea06a5` |
| `nano_q8_meta.h` | 6,409 | `6c4c414d35d7dab78a0c6d8dca53a302420bddfe0f2380b48cb3d9382cc4fe7e` |
| `vocab.json` | 918 | `3bb8d581e6e46e413d65a5aef6f4ed0f7397a2fa35c11445bc9632c0d464e35f` |

## License & Attribution

Teacher model `facebook/mms-tts-gum` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Chabguen yu pøn gwalømguen naba warøwa, yandø chi mamig chigar gøn cha." --voice gum-nano`.
