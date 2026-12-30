# mms-cuk-nano (San Blas Kuna, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **San Blas Kuna** (`cuk`), distilled from `facebook/mms-tts-cuk` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `57e5532f191759bc3670cb902eff7b9c78ebc41691c9ac9a84581cf5d6ea0788` |
| `meta.json` | 1,104 | `a3932ef74338e815e507df80ee9d5791f832052c50bdf3c367f56e9b88f14f15` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 825 | `aa7905f27144637015e4f1d065c1f60b1b35e1c8b9dff1626d0ceec62359db9e` |

## License & Attribution

Teacher model `facebook/mms-tts-cuk` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ar Pedro weyob-ibmar-gusad geger dake, negse nade-gusad." --voice cuk-nano`.
