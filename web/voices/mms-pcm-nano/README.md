# mms-pcm-nano (Nigerian Pidgin, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Nigerian Pidgin** (`pcm`), distilled from `facebook/mms-tts-pcm` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `da08d38cef4aa27ab54a8e1bb3e620cb7726fe5bd1311342f9efd568420a08c6` |
| `meta.json` | 1,104 | `a23c348ff8ea7898f124bb36feb1a6c2d0ced3f074282542bb0ec6aa9fcffad4` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 818 | `09879deaf67c4e8a757ed91824139b144248f2630f334f4169a77153e6e32b6c` |

## License & Attribution

Teacher model `facebook/mms-tts-pcm` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "E se ibi te ti bere e se ibi ti e ba de mo dupe o jesu ni ibi ti e mu mi lo" --voice pcm-nano`.
