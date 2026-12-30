# mms-agx-nano (Aghul, 105,443 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Aghul** (`agx`), distilled from `facebook/mms-tts-agx` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,696 | `4836b9579c6594ccdbf5b685b5acd6c09c5a8474a67a962613ec3b737c37cc1e` |
| `meta.json` | 1,104 | `70d7be7577601bac78f940a2eb7a2bed5a31a1386d0fc5430300393816b8042f` |
| `nano_q8_meta.h` | 6,405 | `2a1e17776e480cef528d7eab1cc30ddab894dcb2ab1df3b041b64a4fa4a328e7` |
| `vocab.json` | 825 | `4d414acdf927180e0d7e45165c7cb0903dee5a1761d6a959a8807485a09ec19e` |

## License & Attribution

Teacher model `facebook/mms-tts-agx` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Малайикди Захарияйис акьуна идже хабар, пайгъамбар ЯхІъя хасе пуна" --voice agx-nano`.
