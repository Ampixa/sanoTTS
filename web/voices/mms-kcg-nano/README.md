# mms-kcg-nano (Tyap, 105,443 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Tyap** (`kcg`), distilled from `facebook/mms-tts-kcg` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,696 | `3d35a1256ccd910a576d1e8f22e9f024ff1aa768c6a52aa417b188a2ea09b93a` |
| `meta.json` | 1,104 | `8fab2adbc79e71ff2935f472d76b6c45bc56ddb8a57b90a0315fd8d75a8fb0ad` |
| `nano_q8_meta.h` | 6,405 | `2a1e17776e480cef528d7eab1cc30ddab894dcb2ab1df3b041b64a4fa4a328e7` |
| `vocab.json` | 798 | `589480040457ca5fd14869f4d91cbd4f0fb82e8a43d3264fc062cebc5ccfb61d` |

## License & Attribution

Teacher model `facebook/mms-tts-kcg` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Di sisak ji Agwaza wa n-fak ada 'nzit ani!" --voice kcg-nano`.
