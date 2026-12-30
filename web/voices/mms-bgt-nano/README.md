# mms-bgt-nano (Bughotu, 104,777 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Bughotu** (`bgt`), distilled from `facebook/mms-tts-bgt` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,040 | `1dba01d6df9b3d040e4cd9a0d9eaec6af0a6299c36461069977b6c243bf5d999` |
| `meta.json` | 1,104 | `5b87ca81e89837c18fdbefe0538ae21b63601678f563c6022e29caca4e8162f2` |
| `nano_q8_meta.h` | 6,401 | `95c6071ca2df3de60c20bf0273e9a872913bba7689f5f6e9c5d30fbce1f2729e` |
| `vocab.json` | 675 | `350b5fd835e4c2bafb22e38157f0180c9a66325aa4d689d0a8ba892f0620ce56` |

## License & Attribution

Teacher model `facebook/mms-tts-bgt` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "lesbiaka gamisia mana me kori free porn tube videos" --voice bgt-nano`.
