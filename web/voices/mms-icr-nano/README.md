# mms-icr-nano (Islander Creole English, 105,517 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Islander Creole English** (`icr`), distilled from `facebook/mms-tts-icr` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,000 | `b869325cef12e2a52073fdce6703550af658485d4027fbb93ad1810b64352f9f` |
| `meta.json` | 1,104 | `3391980a79d0bcd0fa2b662e681afbebab5dfa273b161193680b336775c9c599` |
| `nano_q8_meta.h` | 6,405 | `5c95b30ae5791be000eeb2781ae44089561772ca2d28a27848e3507aedb8dc74` |
| `vocab.json` | 807 | `4229184a89de04529f465bda4de48f547127ecd76904e82df5cfdb4c3c7e515a` |

## License & Attribution

Teacher model `facebook/mms-tts-icr` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Di sinigag ehn de ina wahn sekshan a di toun we singk dong ina di sii." --voice icr-nano`.
