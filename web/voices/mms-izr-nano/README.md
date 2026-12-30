# mms-izr-nano (Izere, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Izere** (`izr`), distilled from `facebook/mms-tts-izr` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `b79efd7d314cd647fcf49233044355becfc8166892793933a7f4cccab651b395` |
| `meta.json` | 1,104 | `4a7d3fc7ebeed241bca8bfd27a41759871c3c63e07076d5e0b8ea7d64f9b09a9` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 823 | `94978c9a90fda2534fdcd096de3fb91b7f532203aff380581a547134e35af6e3` |

## License & Attribution

Teacher model `facebook/mms-tts-izr` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "10 Nizen agwmna'me t nk aBulus iren nong a ta f kut kufu." --voice izr-nano`.
