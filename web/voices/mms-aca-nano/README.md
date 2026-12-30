# mms-aca-nano (Achagua, 105,517 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Achagua** (`aca`), distilled from `facebook/mms-tts-aca` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,000 | `a60219e5d9e64c8aa78e99a447585047a06ec1ab9b9295bd83307ca403e8b90f` |
| `meta.json` | 1,104 | `11ef0f32a8aa7a536366c6e1505078d0518c0b3890d607f049a972186c166fe5` |
| `nano_q8_meta.h` | 6,405 | `5c95b30ae5791be000eeb2781ae44089561772ca2d28a27848e3507aedb8dc74` |
| `vocab.json` | 813 | `f5f80bdc5e5276292dd1182bfb19bb05095365aabff18e742ed28898a87471bd` |

## License & Attribution

Teacher model `facebook/mms-tts-aca` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Náa'a chóniwenai máashiinica sátenai áabai señal jiní éenaa limédaca" --voice aca-nano`.
