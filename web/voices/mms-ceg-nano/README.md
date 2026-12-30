# mms-ceg-nano (Chamacoco, 106,257 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Chamacoco** (`ceg`), distilled from `facebook/mms-tts-ceg` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,960 | `3761faa7af7c89fb821e141ad4327afbf063bb6277afa65e52e8cd80cfffe67a` |
| `meta.json` | 1,104 | `3ab02ac026a4f3d7c0e18fa6011357eb12e625db276cb0cdb656306abf5aa0b5` |
| `nano_q8_meta.h` | 6,409 | `e946c998eb93117882d6d57485256394dd351c4f864f76abc0eb738e579d5dcb` |
| `vocab.json` | 952 | `125f2cba38a5e82ae0baf1239b52abce93b16b04f26004fc59152d4b86729ff7` |

## License & Attribution

Teacher model `facebook/mms-tts-ceg` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Uje sakahachɨs hn ɨr akɨle hn erze yewo uje shish õya ɨre otĩ̵r ɨre." --voice ceg-nano`.
