# mms-gyr-nano (Guarayu, 106,183 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Guarayu** (`gyr`), distilled from `facebook/mms-tts-gyr` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,656 | `bbf691ac20a6cabd115524cb9e892c7fcf8e6c6bcb1ffd523265c803c7123f00` |
| `meta.json` | 1,104 | `5426d40d3b0472ef5bca65e1059414d53f8dc895d529746f64c500e3d44ca8c4` |
| `nano_q8_meta.h` | 6,409 | `14c42e41bee852c0ddea03c0cc2c4c14cfb0c1349ed4717f013e741344ae9c64` |
| `vocab.json` | 937 | `ab27e421c257a6baf93c4e56a095f95abf1b69cf08772d6ba0492ec209313247` |

## License & Attribution

Teacher model `facebook/mms-tts-gyr` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ipare opa omonuha mborerecuareta hebreo ñehe pɨpe serer Armagedón ve." --voice gyr-nano`.
