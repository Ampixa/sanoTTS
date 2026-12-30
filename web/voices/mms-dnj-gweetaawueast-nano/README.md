# mms-dnj-dialect_gweetaawueast-nano (Dan (Gweetaawu East), 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Dan (Gweetaawu East)** (`dnj-dialect_gweetaawueast`), distilled from `facebook/mms-tts-dnj-dialect_gweetaawueast` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `8e91135691cf094c09a0c687d3b3dd4c3a5c9f8445d2b351cc0bbc2ed4e7f0d8` |
| `meta.json` | 1,148 | `a9b6c56c3e23f9bb4f038d5fd9f43cb5b74098c68e8fba095b24284d9ab95dc6` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 874 | `475d50e0e5e56698685f546746a67fa5705ff7cc86e18baf69e7afdc7559df90` |

## License & Attribution

Teacher model `facebook/mms-tts-dnj-dialect_gweetaawueast` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Bhii 'kpongtaadhɛ 'dhiötoyi ꞊ya yö ꞊klöö'." --voice dnj-gweetaawueast-nano`.
