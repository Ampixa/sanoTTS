# mms-gam-nano (Kandawo, 105,295 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kandawo** (`gam`), distilled from `facebook/mms-tts-gam` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,104 | `08d29f6663fa99db92a985c5f880e37df47b384d834d4969d0a5061f77c5caa5` |
| `meta.json` | 1,104 | `3606c878e7563e0a7b331905af7d5cd74821e005ad23e4a48b6e2171e133da16` |
| `nano_q8_meta.h` | 6,405 | `22b7beefba1522be7e7ac6e053ef7a2d0db4fb73dd1b11395424d9750f137da9` |
| `vocab.json` | 766 | `a969773224f0b39e05b49f4717e3bcf7e69d286b472b1353e69707a8fabe2c73` |

## License & Attribution

Teacher model `facebook/mms-tts-gam` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Yene ami una nambane ge solwara okup merke moro mal embe moi." --voice gam-nano`.
