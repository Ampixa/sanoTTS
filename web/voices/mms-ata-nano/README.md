# mms-ata-nano (Pele-Ata, 105,369 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Pele-Ata** (`ata`), distilled from `facebook/mms-tts-ata` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,408 | `1b68623131950f74ba15d2c2e3664e6f0c834f7368cef20eac22c096569d1d2f` |
| `meta.json` | 1,104 | `4a7dd98a9c030eac4c9dab2d6a8cf09b9324d3629c53aa397976b5169b84a477` |
| `nano_q8_meta.h` | 6,405 | `83f061f1df48ea6fbca9d7b513eab3f888f52b9ea927f4dc599852d06ba1cf8d` |
| `vocab.json` | 781 | `13ca288b3ddcda22e424d8ef6439252badeb5e3a3dcf60f499dcd5f1abca337e` |

## License & Attribution

Teacher model `facebook/mms-tts-ata` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Vaivaikala maumautunu ane ane'i ivivikala no anu ne vilesisi kalumo." --voice ata-nano`.
