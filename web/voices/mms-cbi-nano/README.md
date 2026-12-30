# mms-cbi-nano (Chachi, 106,405 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Chachi** (`cbi`), distilled from `facebook/mms-tts-cbi` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,552 | `a1c6ba4ed74d7dbb1485869f2c49536314950a272ff1d291c468dba98abd7290` |
| `meta.json` | 1,104 | `7d10cfa0811a8a2aff60baea69e9706a11ec4599e3535ca9f4f658a07d8f9481` |
| `nano_q8_meta.h` | 6,409 | `54d61ef714537d9697b7b8dac140a6f6c1dccfab4c86d165a201cc973dd6a015` |
| `vocab.json` | 968 | `f0fa47b4ee55adbb0c758c2af21bb29df01f9b9d77c85b5ea6356c1197b3cef0` |

## License & Attribution

Teacher model `facebook/mms-tts-cbi` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "manen bene ya' chunu tusha maanu tya' bain tsainu deechu detave." --voice cbi-nano`.
