# mms-pis-nano (Pijin, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Pijin** (`pis`), distilled from `facebook/mms-tts-pis` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `69f9d9f89157e3dd0780058be5a837d1df6ad24f520c9003ab0ac0432ea6dd4b` |
| `meta.json` | 1,104 | `7353314aa83e3297774902f8a8ff94f63aaea5144d58ab4608a925cffeaaa505` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 818 | `1d44b3519093c1c8127b7e566902169bec8c9cf3d370edd5cd20b8ac43581253` |

## License & Attribution

Teacher model `facebook/mms-tts-pis` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "For 30-fala day finis king no talem Esther for kam lukim hem" --voice pis-nano`.
