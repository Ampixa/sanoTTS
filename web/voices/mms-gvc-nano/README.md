# mms-gvc-nano (Guanano, 106,109 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Guanano** (`gvc`), distilled from `facebook/mms-tts-gvc` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,368 | `c997448469728725d2cc54a4e0b6ce7c40d4d92965f032269e4095ae365b98f0` |
| `meta.json` | 1,104 | `38d17b331a790b26473a010583a9b3702719ec9f0552e3642749985c4a69c821` |
| `nano_q8_meta.h` | 6,409 | `6c4c414d35d7dab78a0c6d8dca53a302420bddfe0f2380b48cb3d9382cc4fe7e` |
| `vocab.json` | 925 | `f7fb1d7e1d353100d487486574a8672218659bf4ea4f1ed8df22b3e1dd9226f8` |

## License & Attribution

Teacher model `facebook/mms-tts-gvc` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ticorore noari suhtiro wete marieni suhtirore wahre." --voice gvc-nano`.
