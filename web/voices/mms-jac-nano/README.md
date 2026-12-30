# mms-jac-nano (Popti', 105,369 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Popti'** (`jac`), distilled from `facebook/mms-tts-jac` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,408 | `4924e7e09667833faeb128913766c077b877293e7593ba626223c334f1a9e577` |
| `meta.json` | 1,104 | `54bc82469fa4c5bc27d99c74e686f77f478223d883d30ec4b63687ee47f00ac0` |
| `nano_q8_meta.h` | 6,405 | `83f061f1df48ea6fbca9d7b513eab3f888f52b9ea927f4dc599852d06ba1cf8d` |
| `vocab.json` | 782 | `7dd42973ae7965b806a9aca1727273e263495bfe15d6e5dba01dfb068cfabcd6` |

## License & Attribution

Teacher model `facebook/mms-tts-jac` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Mach cheyak' yub istx'ojal choche henimanil." --voice jac-nano`.
