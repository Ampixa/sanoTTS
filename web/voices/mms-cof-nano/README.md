# mms-cof-nano (Colorado, 105,443 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Colorado** (`cof`), distilled from `facebook/mms-tts-cof` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,696 | `e400d7aeb012de3d2f1be02f92389e4ec92ea7d5cc7089be43f262c6e34f7968` |
| `meta.json` | 1,104 | `09ab7c402bc131ac0929739dc83277ee5d747d521c50121ab2f6b3e9a582bc1a` |
| `nano_q8_meta.h` | 6,405 | `2a1e17776e480cef528d7eab1cc30ddab894dcb2ab1df3b041b64a4fa4a328e7` |
| `vocab.json` | 800 | `907fbae2f645e7bcfb93dcd86f7f8ea537290dd9bc612e8acb3ed68b304a8976` |

## License & Attribution

Teacher model `facebook/mms-tts-cof` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Junni jerale puyaca junla ya chudinun caquele wiruralarae." --voice cof-nano`.
