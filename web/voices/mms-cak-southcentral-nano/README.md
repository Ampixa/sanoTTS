# mms-cak-dialect_southcentral-nano (Kaqchikel (South Central), 105,517 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kaqchikel (South Central)** (`cak-dialect_southcentral`), distilled from `facebook/mms-tts-cak-dialect_southcentral` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,000 | `79753b51593f4e219a09ee8816f67948e3e8e55851bff73f450845ae257bbceb` |
| `meta.json` | 1,146 | `1b2cc5b173eebd51ffa26624c5ff36705f25bdda3478de6a26e1ecf765700ad0` |
| `nano_q8_meta.h` | 6,405 | `5c95b30ae5791be000eeb2781ae44089561772ca2d28a27848e3507aedb8dc74` |
| `vocab.json` | 853 | `4366d445b70e97c953f84207ff69f6c80aa218c49f20ba307e17a0bb234f43fc` |

## License & Attribution

Teacher model `facebook/mms-tts-cak-dialect_southcentral` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Can chupan c'a ri Luz quix'in-ve, mientras c'a c'o iviq'uin." --voice cak-southcentral-nano`.
