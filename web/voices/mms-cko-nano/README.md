# mms-cko-nano (Anufo, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Anufo** (`cko`), distilled from `facebook/mms-tts-cko` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `87191080bdf9e1cd45d269ede9fbdc6c24d6d921f309ae1dc89ffa5e29028a55` |
| `meta.json` | 1,104 | `adcddfb18d7e37e82f4bbf8eb7e40b881c029b1364532cfcdebe7317c350ce13` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 827 | `2d9442abc813d8ed92eb2e79524f185638b225f2ee732465cb52c20cec972df5` |

## License & Attribution

Teacher model `facebook/mms-tts-cko` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Yiri gusu ti u niwa bo Kristo wuuri i dɛɛ ti wɔ." --voice cko-nano`.
