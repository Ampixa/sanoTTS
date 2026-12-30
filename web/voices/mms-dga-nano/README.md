# mms-dga-nano (Southern Dagaare, 105,517 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Southern Dagaare** (`dga`), distilled from `facebook/mms-tts-dga` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,000 | `25355954bcadbd050f6675c0e8fecc85dfd78b0bd59193bb6cd86eb9c707102e` |
| `meta.json` | 1,104 | `bf402689af85c312875eadafa724e65f55af3d7f6ca4a529ae4fc3463e7fa28f` |
| `nano_q8_meta.h` | 6,405 | `5c95b30ae5791be000eeb2781ae44089561772ca2d28a27848e3507aedb8dc74` |
| `vocab.json` | 815 | `7121c44112cf73387a1e6e96529f67870e8bb1fb15fb0fef1718c5a19970b80f` |

## License & Attribution

Teacher model `facebook/mms-tts-dga` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "TENDAA NENSAABA ZAA YƐLƐSOOBO SOBIE MOƆLOO" --voice dga-nano`.
