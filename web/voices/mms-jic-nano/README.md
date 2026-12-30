# mms-jic-nano (Tol, 106,109 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Tol** (`jic`), distilled from `facebook/mms-tts-jic` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,368 | `8aaca16f6f3662805a8c975aff22b7bd3176270eb40ca5cf6b63bf978718c1bb` |
| `meta.json` | 1,104 | `651bd1893c4df88183c679dceffd13c37aa10717c2d27782b4438833a35cbd2c` |
| `nano_q8_meta.h` | 6,409 | `6c4c414d35d7dab78a0c6d8dca53a302420bddfe0f2380b48cb3d9382cc4fe7e` |
| `vocab.json` | 922 | `42e27348ec1fa3e978593a896f246bb8baa6d8785364efcffdb372c3a7916582` |

## License & Attribution

Teacher model `facebook/mms-tts-jic` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Pajal pülücj tucutsja yupj vender lajay mpes." --voice jic-nano`.
