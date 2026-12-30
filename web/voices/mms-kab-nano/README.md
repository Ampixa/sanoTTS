# mms-kab-nano (Kabyle, 105,739 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kabyle** (`kab`), distilled from `facebook/mms-tts-kab` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,880 | `33d6148212920d6597db51a478b8a3f4ac2cb903c86eabaed6a29c037349cb9a` |
| `meta.json` | 1,104 | `990dca566f74ac11d73c1254cc89c36936fb6a3aa04abd64fa3d81cdc1789491` |
| `nano_q8_meta.h` | 6,407 | `be3499ca55dd556f1a8df7c77246cb945bd41dfe4e86292ae206ed570d948772` |
| `vocab.json` | 862 | `465d01634065b8109863e64cae3cee6ee3d3456cca567215db2fb169bd7875fc` |

## License & Attribution

Teacher model `facebook/mms-tts-kab` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Tamurt n Iṭij i d t-yexttar-ren di yal zzman." --voice kab-nano`.
