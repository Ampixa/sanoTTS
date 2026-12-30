# mms-acf-nano (Saint Lucian Creole French, 105,369 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Saint Lucian Creole French** (`acf`), distilled from `facebook/mms-tts-acf` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,408 | `ce8b8b692d40d4e100b409078cf2fe4e9dad2f1f772b4e18f95474ed092073df` |
| `meta.json` | 1,104 | `e5274d58557ebfb443534e17a4abccf60be80710c64c757a919f20aea391d779` |
| `nano_q8_meta.h` | 6,405 | `83f061f1df48ea6fbca9d7b513eab3f888f52b9ea927f4dc599852d06ba1cf8d` |
| `vocab.json` | 785 | `c12ef6fbd89d4c0c8082ffa39d8a6c200c207412fd68b325de3c6e37e217fe3c` |

## License & Attribution

Teacher model `facebook/mms-tts-acf` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Marisule sé un plas an Sent Lisi ven minit nò di kapital-la, Kastwi." --voice acf-nano`.
