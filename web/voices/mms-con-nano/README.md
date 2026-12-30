# mms-con-nano (Cofán, 105,665 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Cofán** (`con`), distilled from `facebook/mms-tts-con` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,592 | `8291b3bc32fb8c94995b8e585f9c3a00671cdbf470585993bc1ec48f47854814` |
| `meta.json` | 1,104 | `f90d2ba75c8bf7f9eac4e1aba603ef881a41594845f169a4cbe6e8b91f42b4b6` |
| `nano_q8_meta.h` | 6,405 | `7446fd4ddcbe392ba83f17495fe0512a8d1032d8e58353e3becedaa877a40b98` |
| `vocab.json` | 841 | `fb20a008e2c4c50cbdf4f20b38317a3ade697dad961e1e4e0b17c7b4f8fe2b61` |

## License & Attribution

Teacher model `facebook/mms-tts-con` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "cavayoi'ccu qquitssaqque'su caro, a'i semasundeccu'qque." --voice con-nano`.
