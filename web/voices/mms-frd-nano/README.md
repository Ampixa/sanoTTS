# mms-frd-nano (Fordata, 105,073 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Fordata** (`frd`), distilled from `facebook/mms-tts-frd` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,224 | `7c40fdaf0787166ca5a39ff70376f6d1fa4f5f5db4a256a7a33a4cc193153349` |
| `meta.json` | 1,104 | `b59eb2b7358a528a6bbd7c6d72b2b23386dbc33638a0960142841f29d870c72e` |
| `nano_q8_meta.h` | 6,401 | `659e11a1b839ab2270bb72e219bc4eb8f5c4abe91d3b8b2e79a2ac55085ff7ca` |
| `vocab.json` | 729 | `08c40e6bc2dfc44065103e80e46578e97cf89ee5a9ebf44f1ef06b64077951ac` |

## License & Attribution

Teacher model `facebook/mms-tts-frd` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Sir ramtoran kumal dalam ma rafyafin nir fuat." --voice frd-nano`.
