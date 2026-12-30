# mms-div-nano (Dhivehi, 106,849 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Dhivehi** (`div`), distilled from `facebook/mms-tts-div` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 187,328 | `142e72d6e554f5dbd53ffbc2cb60e2aba1c081f9f171e1f3d3318572cafa2561` |
| `meta.json` | 1,104 | `c0570d561139122091d9197bdc19da38130fa4503d2b584081cc2bce901f23f6` |
| `nano_q8_meta.h` | 6,409 | `675ffdda45c5b245fa3d27a81af9a6104af6c6a455c175ebd33b2c58e8ce94f9` |
| `vocab.json` | 1,089 | `29a498bd2b58073827fd80a5e4267b2d68eced446b3e0deef1f7d60576990267` |

## License & Attribution

Teacher model `facebook/mms-tts-div` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "އިގިރޭސި ބަހަށް މިބަސް ނެގިފައިވަނީ މިމައުސޯލިއަމް އަށް ނިސްބަތް ކޮށެވެ." --voice div-nano`.
