# mms-ded-nano (Dedua, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Dedua** (`ded`), distilled from `facebook/mms-tts-ded` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `091d21dbd820c1625bb39068f9d33d551f11a41df17004a5ff71c52319abb011` |
| `meta.json` | 1,104 | `c943f479e5124fc1e7e0fc4d110c5fd1c2a37ed10f605d9783174e630fad16cd` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 820 | `2f26eda1d3380f09c2f8bc1092e2873834d69770b16aa1b33167edb289fa28d7` |

## License & Attribution

Teacher model `facebook/mms-tts-ded` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "7Ngeni fingec fingec gboriau fingecgecdeac edeguba mi kpidohona." --voice ded-nano`.
