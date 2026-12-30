# mms-bgr-nano (Bawm Chin, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Bawm Chin** (`bgr`), distilled from `facebook/mms-tts-bgr` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `e593adad306e9b7d362de95f772deb9e58fd25e1591f404605f6ad14a7e03b5c` |
| `meta.json` | 1,104 | `1613370736b285a99a43ca88367c3c4fb12a03d98bb9ff7024679b1d4f0a7bdc` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 825 | `795e85341ab9b2bf2db0baec395bcd5b555c2b0665d5c8d3cc78287ef3cf007e` |

## License & Attribution

Teacher model `facebook/mms-tts-bgr` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Zûn lingnei lakah grep rah an kawih dah tâwn mazei?" --voice bgr-nano`.
