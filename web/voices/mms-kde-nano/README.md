# mms-kde-nano (Makonde, 105,369 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Makonde** (`kde`), distilled from `facebook/mms-tts-kde` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,408 | `c1c331c4a0af59f45205eb228bdcc09e058596bc86979b1ebf4a6b0270148c2d` |
| `meta.json` | 1,104 | `c9487571c8f810082f6ccec22d86e8053f4948fd5bfa91eeb54563736e4f41a7` |
| `nano_q8_meta.h` | 6,405 | `83f061f1df48ea6fbca9d7b513eab3f888f52b9ea927f4dc599852d06ba1cf8d` |
| `vocab.json` | 788 | `778da4490d2a90d2b0d22a7f5cf5f525e41cf00cb6cb04d29ec2aa6414d25032` |

## License & Attribution

Teacher model `facebook/mms-tts-kde` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Lilove alino lihumile baada ya chilambo chohechohe kupanyana ding’ondo ding’ulu dimbili." --voice kde-nano`.
