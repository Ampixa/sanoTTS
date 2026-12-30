# mms-gnd-nano (Zulgo-Gemzek, 105,517 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Zulgo-Gemzek** (`gnd`), distilled from `facebook/mms-tts-gnd` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,000 | `a5f2044663d8d892f0acd89a4eda0053a295475506764664431822e6782b92e2` |
| `meta.json` | 1,104 | `c8088ad1c14aefa11d98c0c97cc80f07aa4d2bf4bb0290d262398f8d3dc7af24` |
| `nano_q8_meta.h` | 6,405 | `5c95b30ae5791be000eeb2781ae44089561772ca2d28a27848e3507aedb8dc74` |
| `vocab.json` | 815 | `8bfab0d4ea2a96e3d04f66beebf6ec075c27a43e7c23d42d7fcfbe7cd1b44112` |

## License & Attribution

Teacher model `facebook/mms-tts-gnd` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "I lìwiŋ gà mburma ata ka, wele duwa a riŋ makùlà ahər ŋa." --voice gnd-nano`.
