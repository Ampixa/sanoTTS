# mms-bwu-nano (Buli (Ghana), 104,925 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Buli (Ghana)** (`bwu`), distilled from `facebook/mms-tts-bwu` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,632 | `29824775687a8799cea9a4b5bf8750b56bb2b226a306eb0c146abc91870a52f6` |
| `meta.json` | 1,104 | `eb61956811553495372c1c0a14efd7a28b645e86ae4620094c4f2ab363b6ed3d` |
| `nano_q8_meta.h` | 6,401 | `537a8399f8846ea8155f2c0f9f485efb7cf0d12e5e1587075c57b2228b1a5563` |
| `vocab.json` | 701 | `a72cb12cc6cfd7ed9b9fc7aee70b47f77d69085f64f7b0c36ed375297a24bcac` |

## License & Attribution

Teacher model `facebook/mms-tts-bwu` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Wa kokpiesaa meena po, ka naawa Deevid jam le wa kokpie kpak." --voice bwu-nano`.
