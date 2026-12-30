# mms-quz-nano (Cusco Quechua, 105,665 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Cusco Quechua** (`quz`), distilled from `facebook/mms-tts-quz` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,592 | `692ca6f715bf059a4947d923bc349e45d1f7f47402a2875aa0a35b5e1a49e1fe` |
| `meta.json` | 1,104 | `98deebf7e80a6aab0eb68daeef9c2d02888fbd448a59cafdea8b4f1c61cef6a0` |
| `nano_q8_meta.h` | 6,405 | `7446fd4ddcbe392ba83f17495fe0512a8d1032d8e58353e3becedaa877a40b98` |
| `vocab.json` | 839 | `270101f1bbdb9114b1c7aa167bea8fdc0b56e2de8862f9e46f01649722330f00` |

## License & Attribution

Teacher model `facebook/mms-tts-quz` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "6 Paykuna chaypi kashaqtinkutaq wachakunan killaqa hunt'akurqan." --voice quz-nano`.
