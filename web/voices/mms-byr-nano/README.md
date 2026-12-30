# mms-byr-nano (Baruya, 105,665 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Baruya** (`byr`), distilled from `facebook/mms-tts-byr` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,592 | `b5c22103a685694612cd23946b39bf9e28418533968f4c701ed9456e13ed5028` |
| `meta.json` | 1,104 | `07484b45a9bfb02495aaea16ca2a1b7652f584de94c478c335d91075339ec1ab` |
| `nano_q8_meta.h` | 6,405 | `7446fd4ddcbe392ba83f17495fe0512a8d1032d8e58353e3becedaa877a40b98` |
| `vocab.json` | 832 | `9f92e8520a3c4d065cc6c3173cda103fa90403d4f7e9bada73256a811f5a5152` |

## License & Attribution

Teacher model `facebook/mms-tts-byr` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Kɨraazɨtɨyai Gotɨyare dɨragɨnaangei sɨmunyavɨ yune aaya kaavɨlyarɨnesɨ." --voice byr-nano`.
