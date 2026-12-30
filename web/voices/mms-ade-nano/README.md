# mms-ade-nano (Adele, 105,887 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Adele** (`ade`), distilled from `facebook/mms-tts-ade` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,472 | `49d94a598fae4ba59cb66994f6f5e7f5ef732ec83e1beca0f9ad3480289e0220` |
| `meta.json` | 1,104 | `f475ff84ddbb379421eed1dc45f7a1a4dacea483400604025703942a7b9923b6` |
| `nano_q8_meta.h` | 6,409 | `711b33e37492cd4223f74e7432c060bc6ea95ed5cf281d9f21ce9fd0d14aa664` |
| `vocab.json` | 885 | `c6e94a48570d447a8fbce15dedc8610bc9f90e5bcf4b73b0ce5433f29044ce45` |

## License & Attribution

Teacher model `facebook/mms-tts-ade` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Âwô n di Nkpa Wotolâ gâtâ Wurubwarâ â dõ â sæ alâ âã bã ba fô." --voice ade-nano`.
