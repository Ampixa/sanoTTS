# mms-bao-nano (Waimaha, 106,257 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Waimaha** (`bao`), distilled from `facebook/mms-tts-bao` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,960 | `6604052e9816ffa4668ff88bde2807ff95fc1674bf89bcbd0dc9ef4c242719b8` |
| `meta.json` | 1,104 | `bb1139cb4eda5864e666866bdd4bde1b656d3f19b35f01320c014f64587a85f5` |
| `nano_q8_meta.h` | 6,409 | `e946c998eb93117882d6d57485256394dd351c4f864f76abc0eb738e579d5dcb` |
| `vocab.json` | 952 | `91af3d1cbaf43a5e3632616d5114a29f7938b900596d53732a6b2697af7f01ca` |

## License & Attribution

Teacher model `facebook/mms-tts-bao` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ñañarã peere jʉogʉ doogʉ yʉ doowʉ —cʉ̃jare ĩiupi." --voice bao-nano`.
