# mms-car-nano (Galibi Carib, 104,925 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Galibi Carib** (`car`), distilled from `facebook/mms-tts-car` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,632 | `fb922ca0370f4cb428079d349f8f809a3101809c617a327e6331112a26a5cb93` |
| `meta.json` | 1,104 | `95e9cfdece0c8eccef33171d61ccd1a0bc539f54ba2afd0196b2ab27a85351d2` |
| `nano_q8_meta.h` | 6,401 | `537a8399f8846ea8155f2c0f9f485efb7cf0d12e5e1587075c57b2228b1a5563` |
| `vocab.json` | 701 | `2134e6104956b2fb705e681816c2fbeb492390c9f7eb7291f990f2bf7bb14ffc` |

## License & Attribution

Teacher model `facebook/mms-tts-car` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Iwo'my'san moro Simosu wota'nano'to'kon auto taka." --voice car-nano`.
