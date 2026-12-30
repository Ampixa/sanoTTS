# mms-jvn-nano (Caribbean Javanese, 105,517 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Caribbean Javanese** (`jvn`), distilled from `facebook/mms-tts-jvn` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,000 | `01e4383a207e1416671f0fd42f79fd2764e667f5c1ed5b9efa1aeb9baa7d950a` |
| `meta.json` | 1,104 | `126998166ebcf87bbf4f6b9494744b687be1246da3210d217d3f05b3f945e9d3` |
| `nano_q8_meta.h` | 6,405 | `5c95b30ae5791be000eeb2781ae44089561772ca2d28a27848e3507aedb8dc74` |
| `vocab.json` | 807 | `8167993f8d878cdc8b72bcc6c9ad37e1bfaf8d3681548f9548820a2f19750c36` |

## License & Attribution

Teacher model `facebook/mms-tts-jvn` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Wujuté ya bangsa Israèl sing diaku anak karo Gusti Allah." --voice jvn-nano`.
