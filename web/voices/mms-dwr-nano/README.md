# mms-dwr-nano (Dawro, 105,147 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Dawro** (`dwr`), distilled from `facebook/mms-tts-dwr` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `94cbfb3a4c903e48e7824100c117b9309dff5d4232c1c332f45ff9e4e9f74165` |
| `meta.json` | 1,104 | `3bc915a0b54f07faa7d2cbd50e74e6052d6df64a42df80fdddfda7cb1381439e` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 740 | `f324e4301a6e10694a1cbe141b34a5fa423730d53fab261b5ffd782a93229b71` |

## License & Attribution

Teacher model `facebook/mms-tts-dwr` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Kaatiyaa Daawite, Ooriyaa machchattippe Solomona yeleedda." --voice dwr-nano`.
