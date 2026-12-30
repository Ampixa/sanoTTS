# mms-ifu-nano (Mayoyao Ifugao, 105,147 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Mayoyao Ifugao** (`ifu`), distilled from `facebook/mms-tts-ifu` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `8f44f83156537dcaa2b1124876fc055dd2e362c9bc832f7c6bc7615634dd61e1` |
| `meta.json` | 1,104 | `2715b9700c7609687ef16da1a3f37d2708fa617b2c91dccaf54cf85538f93c48` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 741 | `92c3fb2e7bc0bb68807159451118ee49cb391b58badb8277285164b4ed3a4523` |

## License & Attribution

Teacher model `facebook/mms-tts-ifu` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ja chin nun-apechoy ja nun-apilay ja temmenong cha." --voice ifu-nano`.
