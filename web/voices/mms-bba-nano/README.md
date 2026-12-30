# mms-bba-nano (Baatonum, 105,517 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Baatonum** (`bba`), distilled from `facebook/mms-tts-bba` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,000 | `7356f5475f21682b9e32448be9d5fc1e33b1c5895b7bec942ec31b67516c20fb` |
| `meta.json` | 1,104 | `ad6b734f2d81b55c2b6d6f78b1aff56dbbd1b3ae3168213a761b92e71ee902f4` |
| `nano_q8_meta.h` | 6,405 | `5c95b30ae5791be000eeb2781ae44089561772ca2d28a27848e3507aedb8dc74` |
| `vocab.json` | 818 | `9762936cf33ec89cba885cf4fe706970776142f7e5215535f9f0ebec6517567c` |

## License & Attribution

Teacher model `facebook/mms-tts-bba` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Na tirenu mwa ben nɔman di ni ba Yuuba yorua be ba wãa Damasiɔ." --voice bba-nano`.
