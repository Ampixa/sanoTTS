# mms-bps-nano (Sarangani Blaan, 105,147 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Sarangani Blaan** (`bps`), distilled from `facebook/mms-tts-bps` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `793e5321977a0d548cf6274d4ec563bbaf22d716dbcdbf0f4fe902fdb5c6380d` |
| `meta.json` | 1,104 | `7753dc7eae938c3f138848603633a5ee71b5fb8afeeece4db7fc12195a730826` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 747 | `e53de159e2062a77bb17e33d52d77a8e297bed7517f2987f7b079f99896d871c` |

## License & Attribution

Teacher model `facebook/mms-tts-bps` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Kakelgu gambet kakel i to tmaku, du landè gmadè ku tan i duh dun." --voice bps-nano`.
