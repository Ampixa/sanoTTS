# mms-imo-nano (Imbongu, 105,147 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Imbongu** (`imo`), distilled from `facebook/mms-tts-imo` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `bbf268b5f1cc9705e1b26f831024056066fe881bd6605ec9137dee3b68221442` |
| `meta.json` | 1,104 | `793d07d4f4e01b223b0c178313c2b37a2a1da73558c52bd11fbcb141b7db8ab4` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 740 | `60de8ac178d6830892b3ba52e9930319067de5dff572248fbb80992994553efd` |

## License & Attribution

Teacher model `facebook/mms-tts-imo` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Imbo awininga ulu pulu kerima kamukumu mainye pupili Goteni altopa naa." --voice imo-nano`.
