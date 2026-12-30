# mms-hvn-nano (Sabu, 104,925 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Sabu** (`hvn`), distilled from `facebook/mms-tts-hvn` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,632 | `985f6eaf6e119d7bf4ae3432daa52fd39fa9bd3cfb73ba3a46e181a50576cc9c` |
| `meta.json` | 1,104 | `969864b6324d5a41b92e339214228b6bc301982243b09273ea7258a323d8ff2d` |
| `nano_q8_meta.h` | 6,401 | `537a8399f8846ea8155f2c0f9f485efb7cf0d12e5e1587075c57b2228b1a5563` |
| `vocab.json` | 703 | `e09cf0309f9e6bac5e8d6001a6816943840f6f83f082174e993a67c4ec19a3bd` |

## License & Attribution

Teacher model `facebook/mms-tts-hvn` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Noo lema he dèu ti telora mone hèpo kewèlu pa dꞌara agama Jahudi." --voice hvn-nano`.
