# mms-ikk-nano (Ika, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Ika** (`ikk`), distilled from `facebook/mms-tts-ikk` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `9837363471ff26d105d36309a1d54ca950be6d7b27cc7c764591007dad2916d6` |
| `meta.json` | 1,104 | `6148f8a98a37380b151691f998705b97199e6969fb590aa0b31574bd3e04b061` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 831 | `119b75ca67cb55c773178b3b7c7ee365dbf59c028ee9d8bc7f02497db2eaab15` |

## License & Attribution

Teacher model `facebook/mms-tts-ikk` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Osolobuẹ wụ Onyẹ-nzụọpụha ẹnyi lẹ Kristi wụ Jesu onyẹ ẹnyi gi dọn ẹnya tumẹ m." --voice ikk-nano`.
