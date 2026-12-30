# mms-cap-nano (Chipaya, 106,183 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Chipaya** (`cap`), distilled from `facebook/mms-tts-cap` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,656 | `f517c3efaa477bbc021cd7072b8d4bf78cc3e3370227508489d9cc822e93ce4c` |
| `meta.json` | 1,104 | `0afd5e94b84f88dbaba845432a94cf418db42c83f8ea9a0e5a69883b625853eb` |
| `nano_q8_meta.h` | 6,409 | `14c42e41bee852c0ddea03c0cc2c4c14cfb0c1349ed4717f013e741344ae9c64` |
| `vocab.json` | 938 | `affccb3c3c0524ca5421af431e110c2523967e71d16f25e73bafad19ba923c91` |

## License & Attribution

Teacher model `facebook/mms-tts-cap` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Niźaśa ućhumnakki śiśśa ti xañchichiś qamkanaki Yöś Tatźkiśtan aźkinź qamćha." --voice cap-nano`.
