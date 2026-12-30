# mms-kao-nano (Xaasongaxango, 105,295 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Xaasongaxango** (`kao`), distilled from `facebook/mms-tts-kao` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,104 | `9086310f011715489c8dd5b3b450c314807eac5f00a9e77f5b54c69de153fce1` |
| `meta.json` | 1,104 | `dd73bfd2aae8ac8ec0940b698a3dfade60079031b2496b379d73eae766db041e` |
| `nano_q8_meta.h` | 6,405 | `22b7beefba1522be7e7ac6e053ef7a2d0db4fb73dd1b11395424d9750f137da9` |
| `vocab.json` | 772 | `f02226e1105b64c54d2985488236e5def9e800841081d28dccc18c25bb906f18` |

## License & Attribution

Teacher model `facebook/mms-tts-kao` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Alu xana i lo silo to x'alu be moxo xontonna." --voice kao-nano`.
