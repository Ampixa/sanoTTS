# mms-ifk-nano (Tuwali Ifugao, 105,443 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Tuwali Ifugao** (`ifk`), distilled from `facebook/mms-tts-ifk` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,696 | `87ec1c19e01d1bf2319242839399f3d4687016a84010f7c389236dea5b46ef0d` |
| `meta.json` | 1,104 | `40393277b6eeb5ac8f8388c35bd198e75f20f1b99b6202c002e41cddee98e9f4` |
| `nano_q8_meta.h` | 6,405 | `2a1e17776e480cef528d7eab1cc30ddab894dcb2ab1df3b041b64a4fa4a328e7` |
| `vocab.json` | 792 | `0230a98079943a729f92341b3c2bb6af53583deb7faf012a27f5c872279e2733` |

## License & Attribution

Teacher model `facebook/mms-tts-ifk` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Hituwen gaga-ihon tagu ya mipaeh impierno ta munholholtap hidi ta inggana." --voice ifk-nano`.
