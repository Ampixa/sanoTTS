# mms-azb-nano (South Azerbaijani, 105,813 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **South Azerbaijani** (`azb`), distilled from `facebook/mms-tts-azb` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,184 | `642000bf4d8f9d242f89c6e9aac07dc01e54a8ac2d5459740e6b5b612c16da64` |
| `meta.json` | 1,104 | `cc80f2a5174f783baef4e8eb5f74e3bb2ebc736c55cd2c0099108f46ad218e2d` |
| `nano_q8_meta.h` | 6,408 | `8e34199a7440819656cd8ebd360e029e266842fd3c82159e12f32f1f2b3f20cb` |
| `vocab.json` | 893 | `dfbeed795cb3e6a7e009d41356751b7e0afebca12252c241219539686bc23dfa` |

## License & Attribution

Teacher model `facebook/mms-tts-azb` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "سئوینیرم کی من گئجیکسم ده بو گون باشلاییرام ." --voice azb-nano`.
