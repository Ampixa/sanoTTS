# mms-adj-nano (Adioukrou, 106,331 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Adioukrou** (`adj`), distilled from `facebook/mms-tts-adj` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,248 | `1cd144b403c8fe9dd79b211014c450a5d87c1c4920948608c5629e19d3e256c1` |
| `meta.json` | 1,104 | `46d63d2f4969b9ddf17d69ca0829549939853f18ef296e3d6fe8512829aeabd2` |
| `nano_q8_meta.h` | 6,409 | `d701dba32fbb1262204208a0459c8cb2b82a343129d8772755a6a11765b357c7` |
| `vocab.json` | 966 | `46aa1df9f3dc7eaa98a2d841693cd820a55bfeaaf2a6917af39753217335bfcf` |

## License & Attribution

Teacher model `facebook/mms-tts-adj` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ɛtŋ jam ɛsɛl a ot ekpr a eke wal es a as luku, ɛtŋ ow iy mulu lɛw yony." --voice adj-nano`.
