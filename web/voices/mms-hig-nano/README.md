# mms-hig-nano (Kamwe, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kamwe** (`hig`), distilled from `facebook/mms-tts-hig` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `5b1f4ea906ee7aec34a29cef2ead2d0ae05fce14816fe9570042d6c35e9a2736` |
| `meta.json` | 1,104 | `db2e2dbf405b560a710cd5957a6b572ba9be18090c60da95ffc5b94529a54a6f` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 827 | `38762340a174f7b0bbf1813c791bb9a637fa33c611d1e9c16b6f7d572c32eb65` |

## License & Attribution

Teacher model `facebook/mms-tts-hig` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Təmburi waá nda pətləshə dagwama-ranjə Kayinu ri?" --voice hig-nano`.
