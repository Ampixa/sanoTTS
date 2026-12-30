# mms-hif-nano (Fiji Hindi, 105,887 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Fiji Hindi** (`hif`), distilled from `facebook/mms-tts-hif` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,472 | `40eddff3e929d051bae6394b3ac1a535c37cd6609653cc5f16695e58d5aad57e` |
| `meta.json` | 1,104 | `38323c85a466d56bc83c9957227b41f76df01612f6bc926b7a6dda9fd6925c2d` |
| `nano_q8_meta.h` | 6,409 | `711b33e37492cd4223f74e7432c060bc6ea95ed5cf281d9f21ce9fd0d14aa664` |
| `vocab.json` | 879 | `cfcc970b0ac60bcf2ef5a2d5fd4ddb47273afce79aa2fc60b74a84d642342e0c` |

## License & Attribution

Teacher model `facebook/mms-tts-hif` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Meray Aaqa Madinay ka Agar Dedaar Ho Jaye" --voice hif-nano`.
