# mms-agn-nano (Agutaynen, 105,887 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Agutaynen** (`agn`), distilled from `facebook/mms-tts-agn` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,472 | `06875f5dc6fc63c5fc90ad521eb5983344d34c3e9416eac0c0ba40d86df74d15` |
| `meta.json` | 1,104 | `327f53b03c5cc67639a707ce8480b5181f8a30757c583a2585342e9eee24af9f` |
| `nano_q8_meta.h` | 6,409 | `711b33e37492cd4223f74e7432c060bc6ea95ed5cf281d9f21ce9fd0d14aa664` |
| `vocab.json` | 875 | `11bb8a8d748fa8ab1e65b14ea6f564a2d18af542586834e7d8f9baf36d688440` |

## License & Attribution

Teacher model `facebook/mms-tts-agn` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "5 Mga matoman na ra ngani, mambeng tanandiang agtakanen nang golik." --voice agn-nano`.
