# mms-ake-nano (Akawaio, 105,295 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Akawaio** (`ake`), distilled from `facebook/mms-tts-ake` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,104 | `9136296d4f77b829aa7992b97f9431892a08518352db3af6242ce92a2cc9029a` |
| `meta.json` | 1,104 | `1901959dc1800321c5d3128b179e1cc383091416aeac9a188647b7e75d5f1e9b` |
| `nano_q8_meta.h` | 6,405 | `22b7beefba1522be7e7ac6e053ef7a2d0db4fb73dd1b11395424d9750f137da9` |
| `vocab.json` | 772 | `9a9a567003e3ee7c9f0de4f150530ab03e33f012e86b897ec980a113bcc390db` |

## License & Attribution

Teacher model `facebook/mms-tts-ake` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "to' asakɨrɨ'pano esi'pʉ imisimɨ arinta kasa." --voice ake-nano`.
