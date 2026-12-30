# mms-itv-nano (Itawit, 105,147 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Itawit** (`itv`), distilled from `facebook/mms-tts-itv` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `0b9358316436e76127c93bab91db8f03da376e74fb063d354abd230ceec4c127` |
| `meta.json` | 1,104 | `23499d28aecbe0d191068222d5e3af6178e1090495157fe0243cae9623cdc92d` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 740 | `6058f6a2bf3f2bff2d66b2ef00f818f716511868fb3317cd2cffb66e06010cf6` |

## License & Attribution

Teacher model `facebook/mms-tts-itv` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Hinnian dudduma kan ira nay nga neturak na nga nararriat nga mantindian." --voice itv-nano`.
