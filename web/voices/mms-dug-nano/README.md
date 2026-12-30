# mms-dug-nano (Duruma, 105,147 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Duruma** (`dug`), distilled from `facebook/mms-tts-dug` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `75e65cc6ecc03216ed80f48a404faeea8142f3b761cba8ab534db781e4e515f4` |
| `meta.json` | 1,104 | `ae6caf5da489ccb0756247bc8da2cf7279785f27a2597296c5a797f6cfc98902` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 741 | `9d9f9ad5300581503339559ce9df279070307512a3b7dcdeb7dcbe4b480c0da0` |

## License & Attribution

Teacher model `facebook/mms-tts-dug` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Na vivi usegere mukono wa kulume wa chihi cha utawali cha Mulungu." --voice dug-nano`.
