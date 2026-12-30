# mms-bud-nano (Ntcham, 106,701 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Ntcham** (`bud`), distilled from `facebook/mms-tts-bud` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 186,736 | `95a1ccb025cb07296354ec142c627deb4b60b363f329a594a3084db4de9c3e84` |
| `meta.json` | 1,104 | `47116a16579ec252dc58d7fbc5f658cc4f2b4601d3186a4d00b93ed73ca5dffa` |
| `nano_q8_meta.h` | 6,409 | `925086db4f0d790bf4518edf1ed6b59e8a86acb370eeb848a6da258bdadde7d0` |
| `vocab.json` | 1,038 | `d65429749526a6378cff2793b47594e34bfb581ce88fd50cda8565e492f9f1bc` |

## License & Attribution

Teacher model `facebook/mms-tts-bud` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "5 U yaa kánní-uee niinee an mɔ́ɔkíǹ-u ní ú dū-u kí bùkun̄ní." --voice bud-nano`.
