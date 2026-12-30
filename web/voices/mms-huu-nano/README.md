# mms-huu-nano (Murui Huitoto, 105,665 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Murui Huitoto** (`huu`), distilled from `facebook/mms-tts-huu` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,592 | `1c771fb28d7e16be7b8edf7534e4bebc9926659a6d89be12b59402dcfe34371b` |
| `meta.json` | 1,104 | `0e01cc105ea1b044bdfeec689ca602fabf8a42001317d3d616759da0766a6188` |
| `nano_q8_meta.h` | 6,405 | `7446fd4ddcbe392ba83f17495fe0512a8d1032d8e58353e3becedaa877a40b98` |
| `vocab.json` | 840 | `cd0bdd32aa5833dafe105ae4569b5d5ed8e3aaf0b6409b290e13b8ec53f6f7c0` |

## License & Attribution

Teacher model `facebook/mms-tts-huu` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Naiñaiño ɨniroina oni dotatajanona, naiñaiño taɨñaiñona iite." --voice huu-nano`.
