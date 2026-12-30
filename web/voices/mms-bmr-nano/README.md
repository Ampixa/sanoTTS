# mms-bmr-nano (Muinane, 105,147 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Muinane** (`bmr`), distilled from `facebook/mms-tts-bmr` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `d8d1377d55289ef32a3470e51297b429fe6e14e6e77c3ec951e5ab1dc7e31159` |
| `meta.json` | 1,104 | `54f93a130a8eb2ef621ba4de01c5eace96b6977faea0f3fcf45aedcbf5f78a47` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 742 | `e3fd7ca4443859d1799d48a8f8ab963c9878e229b0257fea85a91e4c55f4e7ca` |

## License & Attribution

Teacher model `facebook/mms-tts-bmr` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Tollɨro bu seejɨcotamiya seejɨbadɨ uco omoonɨugoco." --voice bmr-nano`.
