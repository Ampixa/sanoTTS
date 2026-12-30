# mms-dgi-nano (Northern Dagara, 106,849 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Northern Dagara** (`dgi`), distilled from `facebook/mms-tts-dgi` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 187,328 | `7617980249bc37e8947e3fa9a8c0ba526cc1e6fb4c8813827d81b9db968e9fed` |
| `meta.json` | 1,104 | `68d2cafb79cfc95b827ba7e160f240a283e2cd0d754ba12e7b42288cf1cb7de5` |
| `nano_q8_meta.h` | 6,409 | `675ffdda45c5b245fa3d27a81af9a6104af6c6a455c175ebd33b2c58e8ce94f9` |
| `vocab.json` | 1,065 | `2adc2d6b48927b607e10659abe27acd5cd93e030fefc2f8cc295d9d6bee2394f` |

## License & Attribution

Teacher model `facebook/mms-tts-dgi` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ʋlɛ n'ʋ a Naaŋmɩn ƴãw k'ʋ ír bom za ɛ so bom za." --voice dgi-nano`.
