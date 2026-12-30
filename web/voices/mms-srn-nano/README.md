# mms-srn-nano (Sranan Tongo, 105,517 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Sranan Tongo** (`srn`), distilled from `facebook/mms-tts-srn` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,000 | `9cb87e80ead6e7e329bf598b14a2ab786cb19b7cba0214a66f225352e79c27e9` |
| `meta.json` | 1,104 | `ff4df246efd789a2d5fda632cfaea37d7d58941242129565b80b11c9925dcef9` |
| `nano_q8_meta.h` | 6,405 | `5c95b30ae5791be000eeb2781ae44089561772ca2d28a27848e3507aedb8dc74` |
| `vocab.json` | 809 | `c833942ae305fa4358f272cbdbb3227f3ed8ea53fac191c387730b5555cf8d4d` |

## License & Attribution

Teacher model `facebook/mms-tts-srn` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ini disi yari o ben a Imperium Romanum wan kondre Meditarranee." --voice srn-nano`.
