# mms-gwi-nano (Gwichʼin, 106,331 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Gwichʼin** (`gwi`), distilled from `facebook/mms-tts-gwi` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,248 | `6569f55c39f7549a8422fa0aab150ee0a6ff6d134681abe283096cbf36d235d2` |
| `meta.json` | 1,104 | `1b29f5f086464f826c88be0855d7c81b92d7af4f9f5416c7299fbca9cded2909` |
| `nano_q8_meta.h` | 6,409 | `d701dba32fbb1262204208a0459c8cb2b82a343129d8772755a6a11765b357c7` |
| `vocab.json` | 954 | `4a848f2e24adc1a2e22739cdb201e8ea975eb49fd90275810d12e5d43e047159` |

## License & Attribution

Teacher model `facebook/mms-tts-gwi` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Below is a sample from a collection of stories told by Belle Herbert." --voice gwi-nano`.
