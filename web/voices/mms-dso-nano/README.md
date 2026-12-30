# mms-dso-nano (Desiya, 105,369 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Desiya** (`dso`), distilled from `facebook/mms-tts-dso` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,408 | `25357acca481faf7caa7c9922f8b23adef2d6871f0b76f661eb36bc96a4ca978` |
| `meta.json` | 1,104 | `c96bdf25201dca3d887832326621b4046d92f8b5c36199abf6319ba3717d7cd5` |
| `nano_q8_meta.h` | 6,405 | `83f061f1df48ea6fbca9d7b513eab3f888f52b9ea927f4dc599852d06ba1cf8d` |
| `vocab.json` | 841 | `37c38ded365e0c854c6338d5eb185bc6de01fce52acd9ad6dae6c82b9bb6868a` |

## License & Attribution

Teacher model `facebook/mms-tts-dso` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "ମୁଇ ସେ ଜାଗା ଚାଡା ବଲି ନ କଇବା ଜାକ ତେଇସେ ରୁଆ ।" --voice dso-nano`.
