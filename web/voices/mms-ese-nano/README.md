# mms-ese-nano (Ese Ejja, 106,331 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Ese Ejja** (`ese`), distilled from `facebook/mms-tts-ese` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,248 | `3eda9970e500e90ae03b927bf8ac90729c43188df3ebf41f4b02c13077513c67` |
| `meta.json` | 1,104 | `ac77d2cf5474fc4a8779366165626e0c10a60d1313b9c6872b602b2c211de9aa` |
| `nano_q8_meta.h` | 6,409 | `d701dba32fbb1262204208a0459c8cb2b82a343129d8772755a6a11765b357c7` |
| `vocab.json` | 956 | `02d5b62595b62c36f3f7e788926d79c16b87655f8827a8a81f4f167f0ef53d58` |

## License & Attribution

Teacher model `facebook/mms-tts-ese` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Eseya Eyacuiñajji ba meeya Jesosa Quito meshi yasijje poeyanaje ese jayojja yamijji" --voice ese-nano`.
