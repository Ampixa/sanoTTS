# mms-alz-nano (Alur, 104,925 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Alur** (`alz`), distilled from `facebook/mms-tts-alz` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,632 | `e85ff88a8f9f6dd388858852c366f28e7c1e4f06cdae9f4fac476da8fcf14215` |
| `meta.json` | 1,104 | `72e5abe802a930500b0b36b786cf54eaed7b211fcca1910ad6b123cd80dd38b4` |
| `nano_q8_meta.h` | 6,401 | `537a8399f8846ea8155f2c0f9f485efb7cf0d12e5e1587075c57b2228b1a5563` |
| `vocab.json` | 701 | `1fa678a4cdda5be7520337e315657e934e1191677226075fcc4642a8ded57728` |

## License & Attribution

Teacher model `facebook/mms-tts-alz` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "kum kwaru migi timo kumeno ba jubila mi ndra." --voice alz-nano`.
