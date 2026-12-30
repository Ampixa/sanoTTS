# mms-glk-nano (Gilaki, 105,813 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Gilaki** (`glk`), distilled from `facebook/mms-tts-glk` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,184 | `1a35339864846b5ac138c726a8c4949a2c718254da5eb15d50ee7f1032d61c22` |
| `meta.json` | 1,104 | `ea8968c5eba6dd6209ac4284553cc04052e12fc6c377f7304595a98b1c12ba8c` |
| `nano_q8_meta.h` | 6,408 | `8e34199a7440819656cd8ebd360e029e266842fd3c82159e12f32f1f2b3f20cb` |
| `vocab.json` | 893 | `88017183a619b3a857515a480cbdbb43b94392a44bdfd55b769f0bbba76ef0b1` |

## License & Attribution

Teacher model `facebook/mms-tts-glk` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "هر چی کی شومأن اَ نمایشنامه میأن ایشنویدی جٚه تورات ایسه." --voice glk-nano`.
