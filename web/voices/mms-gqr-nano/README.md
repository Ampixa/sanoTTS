# mms-gqr-nano (Gor, 105,073 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Gor** (`gqr`), distilled from `facebook/mms-tts-gqr` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,224 | `35bc876cb1353986fa1e31b30520efc3f668d77682916bdc8436400f0e3fd3e9` |
| `meta.json` | 1,104 | `8be02b2d002e65f4ad4871b308cee9a6c8d97549272eac0b42ca89785cc53685` |
| `nano_q8_meta.h` | 6,401 | `659e11a1b839ab2270bb72e219bc4eb8f5c4abe91d3b8b2e79a2ac55085ff7ca` |
| `vocab.json` | 732 | `0ecc5238f0a4ad0351bc9628074702e35144b13b96301be5f4a702589983be50` |

## License & Attribution

Teacher model `facebook/mms-tts-gqr` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ta kɨ dɔ makitu’tɨ kɨ dɔkete kɨ Piyər ndangɨ" --voice gqr-nano`.
