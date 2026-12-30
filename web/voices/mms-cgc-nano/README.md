# mms-cgc-nano (Kagayanen, 105,221 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kagayanen** (`cgc`), distilled from `facebook/mms-tts-cgc` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,816 | `673c2aff1001f2779f6a318f170427d3c2a77e49430f392ec8320f6d4eac7386` |
| `meta.json` | 1,104 | `3fcc794464b87ec4b8db0124e55632a37155148bcfbec755b5ef9b45d9395631` |
| `nano_q8_meta.h` | 6,404 | `fb534e58df766277870e45c51aec76ff14c14e43db3755a27215f19d6f80e947` |
| `vocab.json` | 753 | `70cbcd95b2c7b34918393d90c2124c5e8ddf10f333908bb3ecaa7e71dcd8d6be` |

## License & Attribution

Teacher model `facebook/mms-tts-cgc` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "as promised, here are some pix from the Suzuki motorshow." --voice cgc-nano`.
