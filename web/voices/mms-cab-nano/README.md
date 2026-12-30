# mms-cab-nano (Garifuna, 105,369 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Garifuna** (`cab`), distilled from `facebook/mms-tts-cab` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,408 | `3baaeb35197ff5c938971a3b45e521d8c2303a883eb4ba80aa6093fb3d36f630` |
| `meta.json` | 1,104 | `e00dbfe2053be7b6724bc397aa88c847c97c564101c728d23db91b34991a7e34` |
| `nano_q8_meta.h` | 6,405 | `83f061f1df48ea6fbca9d7b513eab3f888f52b9ea927f4dc599852d06ba1cf8d` |
| `vocab.json` | 789 | `85e0b206c8300b72ae81fc906f481374856ae1cbe2d699ba2147d1387cf12745` |

## License & Attribution

Teacher model `facebook/mms-tts-cab` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Subúsewati giñe luagu megeiwa lan lahimeidun umádaguaü lidan sun ubau;" --voice cab-nano`.
