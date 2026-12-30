# mms-kbq-nano (Kamano, 105,813 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kamano** (`kbq`), distilled from `facebook/mms-tts-kbq` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,184 | `f5271026aa6609af058fb78d7f3e39908eca40f9f957dca4ddc89a9315c46930` |
| `meta.json` | 1,104 | `49d6bec95e8d6fedbacf6539a1fee6a27a2e711e1b138521f129837c9b3b0e56` |
| `nano_q8_meta.h` | 6,408 | `8e34199a7440819656cd8ebd360e029e266842fd3c82159e12f32f1f2b3f20cb` |
| `vocab.json` | 857 | `a68a13b76f65960b081dd008f447f8b739f5744fed3f1cefb6aec27679529348` |

## License & Attribution

Teacher model `facebook/mms-tts-kbq` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Poli'a Timoti Ese Avonkremi'nea Naneke" --voice kbq-nano`.
