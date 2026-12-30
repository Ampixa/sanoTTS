# mms-avu-nano (Avokaya, 107,145 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Avokaya** (`avu`), distilled from `facebook/mms-tts-avu` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 188,512 | `5f71524cd68fe0597c1bdccca7d645c7b45e409a8e9a8c3cb14836786fe0067f` |
| `meta.json` | 1,104 | `403f293f6a889c736697ae8b34aa45bd1eca15153cfc8e17f58098399efe6a44` |
| `nano_q8_meta.h` | 6,409 | `5cb64c571a24b78fecda0eecc1832084da5b46c01c6e9ccdf3ad6eaddf19a06e` |
| `vocab.json` | 1,119 | `26c5ff3b82b79cd24a563c7150e5caa45896565f82151cd2cd0eab1fc4e99719` |

## License & Attribution

Teacher model `facebook/mms-tts-avu` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "9 Gólâ îcâ trá lôsĩ tãndí Ôvârí kâ ʼẽlé dódó ngbá rû îzã tíbê gólâ rî ʼẽ ʼbá rî sĩ." --voice avu-nano`.
