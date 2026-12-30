# mms-gbi-nano (Galela, 105,443 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Galela** (`gbi`), distilled from `facebook/mms-tts-gbi` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,696 | `1d8a217a087b1e8d4ffda1b4655d907b593e51cf7a9cf6db83211c5ca964fa7a` |
| `meta.json` | 1,104 | `1578d4ffed494e4abc2bac1b823412d74f128b4efa4afe3654d5898db6783942` |
| `nano_q8_meta.h` | 6,405 | `2a1e17776e480cef528d7eab1cc30ddab894dcb2ab1df3b041b64a4fa4a328e7` |
| `vocab.json` | 794 | `b59e132e7ef2a7c7383fd04d9059b2563e248a2f9b2a117378bd22778f02fd0c` |

## License & Attribution

Teacher model `facebook/mms-tts-gbi` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "La ma ngale ngone dede ona pomakangaho ma orasi ona o dodoto itotiai yodoto." --voice gbi-nano`.
