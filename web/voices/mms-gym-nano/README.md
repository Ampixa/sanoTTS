# mms-gym-nano (Ngäbere, 106,479 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Ngäbere** (`gym`), distilled from `facebook/mms-tts-gym` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,840 | `3d9bc7c5ff974808fd6794829274efcebfbb05617d4bb0a9d342df39cd887293` |
| `meta.json` | 1,104 | `e790a919385569b4ceb72ee93aef43cfc8313e325bc33b91b003ba439207be58` |
| `nano_q8_meta.h` | 6,409 | `fa40a4c034d1ccc70d7cf81b1b17dfd64ff07c43f9b14b787cb6ac476f9eabbc` |
| `vocab.json` | 983 | `0974646dbbd346a524945ea405c91ec2d6024c0460c9b9fd41f39158540bdde5` |

## License & Attribution

Teacher model `facebook/mms-tts-gym` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "12 Juta Damascote yete abko ni iti kädian nämane Ananías nämane nüne." --voice gym-nano`.
