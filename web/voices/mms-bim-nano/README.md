# mms-bim-nano (Bimoba, 105,221 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Bimoba** (`bim`), distilled from `facebook/mms-tts-bim` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,816 | `df3b7bf687e506c2c850d1d486d28ee8db65477610a6fb3dd37989e5157d3931` |
| `meta.json` | 1,104 | `18901f8c3856984999b211d8d4225a39096e3dc1936e08448d8e35f6c00ded4b` |
| `nano_q8_meta.h` | 6,404 | `fb534e58df766277870e45c51aec76ff14c14e43db3755a27215f19d6f80e947` |
| `vocab.json` | 757 | `4b1b0e2679627fd54368441e08621850fb86c9d9cd3b0338d4f9c0813b737d3a` |

## License & Attribution

Teacher model `facebook/mms-tts-bim` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "anne din teen ki kpanbar na ki gbiint niib nba loon linba na." --voice bim-nano`.
