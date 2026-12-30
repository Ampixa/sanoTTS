# mms-cjs-nano (Shor, 105,813 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Shor** (`cjs`), distilled from `facebook/mms-tts-cjs` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,184 | `042bfef54e44a681013b8b77656bba380c8fd8b6fd7764b2383af775a20b020f` |
| `meta.json` | 1,104 | `01b714c6b54bd0ed892c12b3ba884e470ba066d0490d45715793964e99f8016a` |
| `nano_q8_meta.h` | 6,408 | `8e34199a7440819656cd8ebd360e029e266842fd3c82159e12f32f1f2b3f20cb` |
| `vocab.json` | 894 | `ef89224b0e6177853b36b0fe1a128d0f4b27464fd43450ec0a0b859efeaa0659` |

## License & Attribution

Teacher model `facebook/mms-tts-cjs` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Пирда кижи ээде ле туттырған полбазын, ноо-ноо чердең шығара сӱрӱлбезин." --voice cjs-nano`.
