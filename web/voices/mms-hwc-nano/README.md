# mms-hwc-nano (Hawai'i Creole English, 105,739 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Hawai'i Creole English** (`hwc`), distilled from `facebook/mms-tts-hwc` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,880 | `3219deddc8990004e1ecd68a86911f859c71af687e908a8888f8b0424dd86906` |
| `meta.json` | 1,104 | `fc6c6977b07e5afa7cbaa8ec762b66764717a163b7c12e9007416f8b2863576a` |
| `nano_q8_meta.h` | 6,407 | `be3499ca55dd556f1a8df7c77246cb945bd41dfe4e86292ae206ed570d948772` |
| `vocab.json` | 846 | `87b37670b36902576b548e63c41c5c9900b40b341d589165bdef074c460251dd` |

## License & Attribution

Teacher model `facebook/mms-tts-hwc` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Da prince welcum everybody tu wit me mii fam n mii queen nicki minaj." --voice hwc-nano`.
