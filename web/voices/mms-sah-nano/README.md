# mms-sah-nano (Sakha (Yakut), 106,183 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Sakha (Yakut)** (`sah`), distilled from `facebook/mms-tts-sah` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,656 | `8a4f7410f427a6c4865425d8fc3f4076ea43476399e2815f65ab8d310e21d9a5` |
| `meta.json` | 1,104 | `239f2dfa872fc0f80f2ba4a3cf6c0d4acda70cc21922310080faf5a80d39c6a1` |
| `nano_q8_meta.h` | 6,409 | `14c42e41bee852c0ddea03c0cc2c4c14cfb0c1349ed4717f013e741344ae9c64` |
| `vocab.json` | 959 | `217d9fdf097e6ae12be9d38d59a45ca65ba150fd5b44c2cf0a313775652530eb` |

## License & Attribution

Teacher model `facebook/mms-tts-sah` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ол иhин кинилэр микропроцессор диэн ааттаналлар." --voice sah-nano`.
