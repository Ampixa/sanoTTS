# mms-cak-dialect_santamariadejesus-nano (Kaqchikel (Santa Maria de Jesus), 105,517 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kaqchikel (Santa Maria de Jesus)** (`cak-dialect_santamariadejesus`), distilled from `facebook/mms-tts-cak-dialect_santamariadejesus` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,000 | `f57d31623ee47fb07221d2812f981785b6770a88225d5c31a153160415435cf0` |
| `meta.json` | 1,156 | `336a38d3edf0c439971c5f1f5f4b59b3e88e991eecb5cfe39ae7a33013673025` |
| `nano_q8_meta.h` | 6,405 | `5c95b30ae5791be000eeb2781ae44089561772ca2d28a27848e3507aedb8dc74` |
| `vocab.json` | 863 | `7de5ae12960579bcc62a4e857dffc1fd9c66bff0e19feac735afa18d33355808` |

## License & Attribution

Teacher model `facebook/mms-tts-cak-dialect_santamariadejesus` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Can chupan c'a ri Luz quix'in-ve, mientras c'a c'o iviq'uin." --voice cak-santamariadejesus-nano`.
