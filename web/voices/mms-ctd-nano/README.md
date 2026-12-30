# mms-ctd-nano (Tedim Chin, 105,147 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Tedim Chin** (`ctd`), distilled from `facebook/mms-tts-ctd` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `5c7e9292ae329a386505839cc3f3919e35969b28e17b04c08ebd3ae834e5b407` |
| `meta.json` | 1,104 | `97bf2609a9285c56f6554e11ee4d84b37399b31e8071860c56cece67ed540ccb` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 740 | `5a580a70d7e3160614a600edab1bd80c3f6064ab84b57e185dbd1c9a77e80b5a` |

## License & Attribution

Teacher model `facebook/mms-tts-ctd` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Hih hun laitakin kumpi khua ahi Susa khuapi sunga kumpi tokhom tungah amah tu hi." --voice ctd-nano`.
