# mms-crs-nano (Seselwa Creole French, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Seselwa Creole French** (`crs`), distilled from `facebook/mms-tts-crs` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `2c2bda5b3ef2e0111fd448e330b3d57ebcbfdf03468b28e416b0b51df1846d65` |
| `meta.json` | 1,104 | `2fc4bbc0ca4f80883b066255d9959f714603b2201c993c9710a911d28476567c` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 818 | `d56677e70f6249332f03f6e14e124a8c2e1bbd743b0a99e365d38ba1d75b6f8e` |

## License & Attribution

Teacher model `facebook/mms-tts-crs` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "PREZIDAN MICHEL KANDIDA ELEKSYON PREZIDANSYEL PARTI LEPEP" --voice crs-nano`.
