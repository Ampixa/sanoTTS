# mms-bmu-nano (Somba-Siawari, 105,813 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Somba-Siawari** (`bmu`), distilled from `facebook/mms-tts-bmu` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,184 | `8f401c4e844d6b59da835640f770cb18dede2bff13249922284aaf33e0da96be` |
| `meta.json` | 1,104 | `c44b1f844ecffb9248f71b5062a6fd01c66b35f77eaafff76b9c0b5c15012056` |
| `nano_q8_meta.h` | 6,408 | `8e34199a7440819656cd8ebd360e029e266842fd3c82159e12f32f1f2b3f20cb` |
| `vocab.json` | 859 | `2782cdc7847f1c040bed18d2191b398df74fb08f4d013807fe45a9bc53d616fe` |

## License & Attribution

Teacher model `facebook/mms-tts-bmu` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Miaŋgöra mönö malmal sarakŋi mala kopa malmal aka uruyahöt mi andö qeme." --voice bmu-nano`.
