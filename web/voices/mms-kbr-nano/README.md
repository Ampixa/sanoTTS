# mms-kbr-nano (Kafa, 105,295 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kafa** (`kbr`), distilled from `facebook/mms-tts-kbr` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,104 | `9d03e69a14b8dc65e63c7f2e1ae2d0e08dae62c81f8dfb4203d79bc74cec3c1b` |
| `meta.json` | 1,104 | `206e64e908b31455f0443a74dc048ca8afde9925c54d7946446356737f14095e` |
| `nano_q8_meta.h` | 6,405 | `22b7beefba1522be7e7ac6e053ef7a2d0db4fb73dd1b11395424d9750f137da9` |
| `vocab.json` | 766 | `fe7a8ad236d35513dc4e9a2fe5e89c7872803cec1aed1a07e5725d96fe324baf` |

## License & Attribution

Teacher model `facebook/mms-tts-kbr` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "1 Ebiyee gub, Phawuloosi Ateeni Katamoochee kechiqqi Qorontoos hammiye." --voice kbr-nano`.
