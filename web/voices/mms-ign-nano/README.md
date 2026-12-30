# mms-ign-nano (Ignaciano, 106,109 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Ignaciano** (`ign`), distilled from `facebook/mms-tts-ign` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,368 | `878848e76a93c717cb56d4a4bd529e0a6bb2a3d7b8636c3540521c5b370aa255` |
| `meta.json` | 1,104 | `f692fe0db708eb1f3d0fa0de685b920a5ffaee1834a46fc3c3ec24a4fe560be8` |
| `nano_q8_meta.h` | 6,409 | `6c4c414d35d7dab78a0c6d8dca53a302420bddfe0f2380b48cb3d9382cc4fe7e` |
| `vocab.json` | 917 | `343aa2d63f51fd65e845c2b420192d68fb9efb17d126389efeeb0891d7743f95` |

## License & Attribution

Teacher model `facebook/mms-tts-ign` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Eta nacaicuñaiyahi eta táijurequene yucu, táetiraraisina eta tamuruira." --voice ign-nano`.
