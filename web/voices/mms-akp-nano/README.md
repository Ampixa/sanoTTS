# mms-akp-nano (Siwu, 105,517 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Siwu** (`akp`), distilled from `facebook/mms-tts-akp` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,000 | `2524f11f77e1b5cfd149dabd8dc1bc8f730033da0d5acdf53d77146575499463` |
| `meta.json` | 1,104 | `5058b34c1c5e0b809c4e358d886f50632547f05639f6f24517433e773b555bf4` |
| `nano_q8_meta.h` | 6,405 | `5c95b30ae5791be000eeb2781ae44089561772ca2d28a27848e3507aedb8dc74` |
| `vocab.json` | 813 | `cc4b3bda03c5352b17a4e81783f05e1b3ae3ec2771b2ed4481739f47fc4a98b4` |

## License & Attribution

Teacher model `facebook/mms-tts-akp` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Noa gɔ lopɛ sibɔlɔlɔ imomo gu maturi ikɔdzɛ mama pɛ lona iɖi." --voice akp-nano`.
