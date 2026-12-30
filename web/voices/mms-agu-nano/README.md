# mms-agu-nano (Aguacateco, 105,887 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Aguacateco** (`agu`), distilled from `facebook/mms-tts-agu` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,472 | `5a2150f1f724427e68d381b941f786f1672b888176556c1c2bba56c7f94a225e` |
| `meta.json` | 1,104 | `d323f1c1b2e8f99ea02ad659d2a4e01069c85364535289c4fecb9d695006e556` |
| `nano_q8_meta.h` | 6,409 | `711b33e37492cd4223f74e7432c060bc6ea95ed5cf281d9f21ce9fd0d14aa664` |
| `vocab.json` | 882 | `c6ae44156b5921faa544f1e790f89d6d60e0db009f3cb3dcdd46259f156fd1cd` |

## License & Attribution

Teacher model `facebook/mms-tts-agu` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Nin qui't na katzan tan chisuble'n wunak chi kasajle'n." --voice agu-nano`.
