# mms-chf-nano (Tabasco Chontal, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Tabasco Chontal** (`chf`), distilled from `facebook/mms-tts-chf` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `f566ffcc779a733d777a1212c346e099ab3a0831870a58d7ff8f47d1298be444` |
| `meta.json` | 1,104 | `0c102341f558da674e12935d16875e635d2c40257ec780fb296ae6bb7ab39ed9` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 825 | `12608d1bb10ab75683d79364529b0a929437539a4abd5e5a5ccebfb582d77492` |

## License & Attribution

Teacher model `facebook/mms-tts-chf` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "La Palabra de Dios hecha hombre" --voice chf-nano`.
