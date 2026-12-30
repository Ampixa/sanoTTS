# mms-cmo-script_latin-nano (Central Mnong (Latin), 106,479 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Central Mnong (Latin)** (`cmo-script_latin`), distilled from `facebook/mms-tts-cmo-script_latin` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,840 | `04d10e3e5595092a31d140fb1268c755ea3a500ff6195d0f068de8f11124e11e` |
| `meta.json` | 1,130 | `ef7e0d73c55b4b6516a9eb9baa903362c80fe6c08100eb7318f14ebea3b9e2c1` |
| `nano_q8_meta.h` | 6,409 | `fa40a4c034d1ccc70d7cf81b1b17dfd64ff07c43f9b14b787cb6ac476f9eabbc` |
| `vocab.json` | 1,013 | `15c566215cce284e37c9e7abdd83dc7c4c3c5bbf3a77f2b7d1702d72112110e5` |

## License & Attribution

Teacher model `facebook/mms-tts-cmo-script_latin` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Con buon nhug cung hanh phuc vj co ma va tuj no." --voice cmo-latin-nano`.
