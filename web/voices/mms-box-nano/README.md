# mms-box-nano (Buamu, 106,553 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Buamu** (`box`), distilled from `facebook/mms-tts-box` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 186,144 | `0bf66aab7d15f7365f63170f41019ec58d28cd9de42ad8397524831591c447e8` |
| `meta.json` | 1,104 | `b0a298b448a85a84244e7ea71a46eac502efe5c1169faf35f46a13a9f29515ef` |
| `nano_q8_meta.h` | 6,409 | `f20519dd68096dbeef4b8bcb42bb65c22adaa653d09796c3353d73e113797fd2` |
| `vocab.json` | 1,011 | `a4ff908f8eb0258ce0e9dafb2c10689f8f981bb09c92900a34b2f9ef01e732ec` |

## License & Attribution

Teacher model `facebook/mms-tts-box` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "O ton-sá kohó na hácírí wi wàhiire" --voice box-nano`.
