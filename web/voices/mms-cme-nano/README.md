# mms-cme-nano (Cerma, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Cerma** (`cme`), distilled from `facebook/mms-tts-cme` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `c34314b7bc457a4f246bf4ccaf213e91dd608c3abb653c77d95b7a399ca99657` |
| `meta.json` | 1,104 | `dd4f0d1af48a6356ea3b7e4f96a9f07207fc4cb1cd614fe378c9c608ac498d9f` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 829 | `f67892f1d91be066b0037f64d81be9ddca76d500d6928ba0962b185bd46becb3` |

## License & Attribution

Teacher model `facebook/mms-tts-cme` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "A ne da Yosɛfu saa naa hi suɔ-yo ciɛŋo yogo." --voice cme-nano`.
