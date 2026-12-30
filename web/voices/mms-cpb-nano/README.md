# mms-cpb-nano (Ucayali-Yurúa Ashéninka, 106,331 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Ucayali-Yurúa Ashéninka** (`cpb`), distilled from `facebook/mms-tts-cpb` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,248 | `e7b4f2ccf728141c8ecd407bcf1836f26dd4daf7afeec24822098974b7e65d8d` |
| `meta.json` | 1,104 | `c6b1e6fde90c94cc620981806b7581ec17664c6a469e4d1eb385a6499f8784c4` |
| `nano_q8_meta.h` | 6,409 | `d701dba32fbb1262204208a0459c8cb2b82a343129d8772755a6a11765b357c7` |
| `vocab.json` | 954 | `8033dd46d9219237098e52e87b2e900fa26bad77f42531a5c915c19d65f19f7f` |

## License & Attribution

Teacher model `facebook/mms-tts-cpb` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Jatake romanatyaari itsipa otomipaini jiroka tsinane." --voice cpb-nano`.
