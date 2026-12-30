# mms-ame-nano (Yanesha', 105,813 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Yanesha'** (`ame`), distilled from `facebook/mms-tts-ame` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,184 | `749b6fddbe15abf239c24d4e7e57209151ee6d7360b6767d6573078865dd408b` |
| `meta.json` | 1,104 | `c08d33a7a1dbe1af4be6804ef0957036aeed4d6ba790ceb5e5556b8ffa16bbe4` |
| `nano_q8_meta.h` | 6,408 | `8e34199a7440819656cd8ebd360e029e266842fd3c82159e12f32f1f2b3f20cb` |
| `vocab.json` | 866 | `9975184519793e1f887e92770bb932d6800ee355e3ad91a7b5ff9dba085bc7f5` |

## License & Attribution

Teacher model `facebook/mms-tts-ame` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "ASSAMBLEA GENERAL ñeñt̃ara Naciones Unidas arrpa' orrtatenet" --voice ame-nano`.
