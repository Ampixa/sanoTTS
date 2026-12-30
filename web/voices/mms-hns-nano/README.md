# mms-hns-nano (Caribbean Hindustani, 105,147 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Caribbean Hindustani** (`hns`), distilled from `facebook/mms-tts-hns` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `da55bb281064c3e1210589d05540c834fa450e73322c7a4df82cab3f33b69418` |
| `meta.json` | 1,104 | `95e1ae7d97a11a185ccbf3fd388ea3a7621681dd47df996ecd60064b91892363` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 744 | `f23c0d8713ea1f5f42090ad1e8de88d5270bc58af740df6907b2de41cb9b8b90` |

## License & Attribution

Teacher model `facebook/mms-tts-hns` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Oe Parmeswar ke saath rahat raha aur oe Parmeswar raha." --voice hns-nano`.
