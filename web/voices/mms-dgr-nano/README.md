# mms-dgr-nano (Tlicho, 106,183 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Tlicho** (`dgr`), distilled from `facebook/mms-tts-dgr` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,656 | `cc6e47f3164f3b8a67cffd9c0514fb8e43a872a5343bedf5ef4ce30f24e35edc` |
| `meta.json` | 1,104 | `5718313de764ff8c0a8e6f5a080434896a7abbf98f77b1e450ab54cca0d9377b` |
| `nano_q8_meta.h` | 6,409 | `14c42e41bee852c0ddea03c0cc2c4c14cfb0c1349ed4717f013e741344ae9c64` |
| `vocab.json` | 936 | `8e019c5bca7e339142c4877f01a1adf71bc951fd2b3305eb4578e3c060d00814` |

## License & Attribution

Teacher model `facebook/mms-tts-dgr` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ededı̨ wet'à ts'eedaa sìı dǫ gha dzęh nı̨ı̨dı̨ı̨ lanì." --voice dgr-nano`.
