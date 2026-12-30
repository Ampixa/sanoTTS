# mms-agd-nano (Agarabi, 105,147 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Agarabi** (`agd`), distilled from `facebook/mms-tts-agd` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `15d69c26e428f4b8af108094f89429f8cd916eeedc3ab0666328eced3184f2c7` |
| `meta.json` | 1,104 | `32d935567b632f83563f69af7cf425aa292003a072b24bd61ba3b4a436addabb` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 745 | `a6c997e33ac909809d3b4c8a809f3135d434f1e2887801ac65c2aaec80d9f522` |

## License & Attribution

Teacher model `facebook/mms-tts-agd` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "3Yuda maen Peresin nú Seran nú afóe ifo míkan iyampon anóe maen Tamari ino." --voice agd-nano`.
