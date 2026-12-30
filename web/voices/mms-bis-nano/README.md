# mms-bis-nano (Bislama, 104,925 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Bislama** (`bis`), distilled from `facebook/mms-tts-bis` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,632 | `e8afbb660901ed86d8fcd55b55f61c3409ae6cd4d8edba574269ac934144b1b7` |
| `meta.json` | 1,104 | `03f81ea1ae1a6e11eeef1d44ac1fbdd8264b1ab66b8f897cb7ce65c3b0363457` |
| `nano_q8_meta.h` | 6,401 | `537a8399f8846ea8155f2c0f9f485efb7cf0d12e5e1587075c57b2228b1a5563` |
| `vocab.json` | 701 | `9423b1616db06cbe441d950d025281f9bd7b0405e9ead889fdd6f9df0a0f954c` |

## License & Attribution

Teacher model `facebook/mms-tts-bis` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Evri man mo woman i defren, mo i gat wan defren wok blong mekem." --voice bis-nano`.
