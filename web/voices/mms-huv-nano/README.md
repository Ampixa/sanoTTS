# mms-huv-nano (San Mateo Del Mar Huave, 105,665 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **San Mateo Del Mar Huave** (`huv`), distilled from `facebook/mms-tts-huv` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,592 | `aa74ea197150f11086c21042490f2e5d751e7af10a55cc34aab8b74be86a65b4` |
| `meta.json` | 1,104 | `b6e3ee7cc128e302f6ca24aab4c8a7de690443b65cb6519ad8cefc4735f5f39d` |
| `nano_q8_meta.h` | 6,405 | `7446fd4ddcbe392ba83f17495fe0512a8d1032d8e58353e3becedaa877a40b98` |
| `vocab.json` | 839 | `a605f847e8b0092feb07bd47f3eff3bca30f5304cdc33534c3159f8ddcffceef` |

## License & Attribution

Teacher model `facebook/mms-tts-huv` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "16 mesajan wüx meáwan nipilan nguineay alndom mawüw wüx asoetiw." --voice huv-nano`.
