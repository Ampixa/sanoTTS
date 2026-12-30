# mms-che-nano (Chechen, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Chechen** (`che`), distilled from `facebook/mms-tts-che` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `9f34253a9b233415143aae013d13f22b61e476603bd6a94bca885457778a001d` |
| `meta.json` | 1,104 | `b797c3aad97df04cd660bbac8052d8e3cab27734fa804ca4cf2aceb345a8331d` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 851 | `d92b5c22654593ee47bbcdc78b5a83aa8ee5e155167611ed72d7abb1189336f2` |

## License & Attribution

Teacher model `facebook/mms-tts-che` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Дукха нахана хазахетар хир ду иза дуьнен чу валарна." --voice che-nano`.
