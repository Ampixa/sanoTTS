# mms-ctu-nano (Chol, 105,665 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Chol** (`ctu`), distilled from `facebook/mms-tts-ctu` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,592 | `9bae342a5f6da85c78979f8eadc0a85f9b60868aec0459b67fd01d63d6a9c324` |
| `meta.json` | 1,104 | `0c9902175e386e36a17070dcb0bbffbbfe4dcc9ac086086278f663040cb12133` |
| `nano_q8_meta.h` | 6,405 | `7446fd4ddcbe392ba83f17495fe0512a8d1032d8e58353e3becedaa877a40b98` |
| `vocab.json` | 839 | `3ae82d39bd33169ec78d2d4790130c5d6969601766cb640e1aa3c1ef27651353` |

## License & Attribution

Teacher model `facebook/mms-tts-ctu` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Junchajp jach i t'an winicob ti pejtelel pañimil." --voice ctu-nano`.
