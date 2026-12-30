# mms-cax-nano (Chiquitano, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Chiquitano** (`cax`), distilled from `facebook/mms-tts-cax` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `889ec676706a1a5ec6df4442b4555c009cffe517f2cb7798df228da16f34fbd2` |
| `meta.json` | 1,104 | `ef2f4310e32f14ac8ae19066ed45c2d32e76b34bbbdb21e21e420650dfa1dd00` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 827 | `98796c6547d747103fdc280c8120069ab01fd0143236c3f4c4f4ba52d2cf4c18` |

## License & Attribution

Teacher model `facebook/mms-tts-cax` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ui axɨna sane isamutema yarusɨrɨx nomɨnantɨ uimia." --voice cax-nano`.
