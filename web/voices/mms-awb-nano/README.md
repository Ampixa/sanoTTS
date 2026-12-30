# mms-awb-nano (Awa (Papua New Guinea), 105,517 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Awa (Papua New Guinea)** (`awb`), distilled from `facebook/mms-tts-awb` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,000 | `7b0777a8cccffcbad2921d1f8e7edf2ff87f5821c61c492a5ba1992a7e15d612` |
| `meta.json` | 1,104 | `c8292b05e08337093e29fe3bba47ec8149fb75766ab2906aca5cc06bac0d6fd6` |
| `nano_q8_meta.h` | 6,405 | `5c95b30ae5791be000eeb2781ae44089561772ca2d28a27848e3507aedb8dc74` |
| `vocab.json` | 810 | `3bc5a33c2180193ff7c826eeab15510de0a50159f66bd8ac89e69778cef52bcd` |

## License & Attribution

Teacher model `facebook/mms-tts-awb` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Wehukení wenáwíq Ánáníási wene ahre áwíq Sapairae." --voice awb-nano`.
