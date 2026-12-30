# mms-bjr-nano (Binumarien, 105,813 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Binumarien** (`bjr`), distilled from `facebook/mms-tts-bjr` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,184 | `b9a57e01e311fa3609a4a4c3f6664a95e8ffe789560f0e8738ba64fc95fc72d5` |
| `meta.json` | 1,104 | `1a80d3d1911715095e775d0f3cc8c6c08b0c6f2b5eb925b7f345203e3d6e7d5b` |
| `nano_q8_meta.h` | 6,408 | `8e34199a7440819656cd8ebd360e029e266842fd3c82159e12f32f1f2b3f20cb` |
| `vocab.json` | 865 | `bd9e777d417c567f7029ba6a10f040c50805d39de7a8b991bd1020bbd9522c84` |

## License & Attribution

Teacher model `facebook/mms-tts-bjr` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Mi-afeeka ufara foorá Yísufa Ánutuna faqa márinau." --voice bjr-nano`.
