# mms-bjv-nano (Bedjond, 105,221 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Bedjond** (`bjv`), distilled from `facebook/mms-tts-bjv` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,816 | `0afa9deec2d2934f90fce82d6622eadb4b45290fd2a6f10eca2553e2787a6a16` |
| `meta.json` | 1,104 | `f3cb85085ee2e4423b0dd3835e6b14f76962d86b1ca577209f19beb841590d99` |
| `nano_q8_meta.h` | 6,404 | `fb534e58df766277870e45c51aec76ff14c14e43db3755a27215f19d6f80e947` |
| `vocab.json` | 763 | `6a6b5c77d7379d5f6f5a43d46fdb70b1eac8185e6de94d2ab03b338af2dd970d` |

## License & Attribution

Teacher model `facebook/mms-tts-bjv` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "1 Mi Pol kɨ nje kaw kɨlə lə Jəju Kɨrɨsɨ kɨ go ndɨgɨ tɨ lə Luwə." --voice bjv-nano`.
