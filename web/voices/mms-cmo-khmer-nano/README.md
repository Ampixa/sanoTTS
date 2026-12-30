# mms-cmo-script_khmer-nano (Central Mnong (Khmer), 107,071 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Central Mnong (Khmer)** (`cmo-script_khmer`), distilled from `facebook/mms-tts-cmo-script_khmer` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 188,208 | `4a3b445a25ab7899fa10cf02c9114349456e866490f51226951626bc3f8d177c` |
| `meta.json` | 1,130 | `3a8c9a7fca6c5809e0b5a71884737d44cd495af9eac10f41203b75a5ac39a6b6` |
| `nano_q8_meta.h` | 6,409 | `78cddebc18addd434369aab8f57684e1bf46ed7edaf8da9ec5caba09db89590d` |
| `vocab.json` | 1,210 | `ec101b77cb8486d763c89aaf95f996eea1c57ffe1cb387d327d353b6e475cb01` |

## License & Attribution

Teacher model `facebook/mms-tts-cmo-script_khmer` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Bài viết sau đây sẽ hướng dẫn bạn cách làm món tôm xóc tỏi hấp dẫn." --voice cmo-khmer-nano`.
