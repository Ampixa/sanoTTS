# mms-acn-nano (Achang, 105,665 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Achang** (`acn`), distilled from `facebook/mms-tts-acn` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,592 | `9a22e1270a727bc70e3a5dd40d51be2baf17f30e0e1c72c3486559c60419c1d2` |
| `meta.json` | 1,104 | `bf4d80ee85a1c88d901ba7b07c56d00c9422d2746f074d09af673025cf9e6042` |
| `nano_q8_meta.h` | 6,405 | `7446fd4ddcbe392ba83f17495fe0512a8d1032d8e58353e3becedaa877a40b98` |
| `vocab.json` | 833 | `e31275d7aff980e33f9921438a56c75ba37de2d8e3051946b30ce5b430468a65` |

## License & Attribution

Teacher model `facebook/mms-tts-acn` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "There is still need for more spellcheck and hyperlinks." --voice acn-nano`.
