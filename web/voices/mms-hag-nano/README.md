# mms-hag-nano (Hanga, 105,147 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Hanga** (`hag`), distilled from `facebook/mms-tts-hag` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `31d9ab0ac6901a16f019077644bf2675365bbd3d82f5dfa2f2c8da35e28a8ce3` |
| `meta.json` | 1,104 | `f10c8558911e17db32d5fb70fc3e05c1a80f682e6ecc0c394a8f469f2fb375d3` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 741 | `8aa7f60cc82a9416f5bd96fbd570762bb6af465f2ffccd0dfdec5c8cb5ab7c03` |

## License & Attribution

Teacher model `facebook/mms-tts-hag` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Taaru zaa Naawunni yi ti seesi o n moligira la zoo n paasira." --voice hag-nano`.
