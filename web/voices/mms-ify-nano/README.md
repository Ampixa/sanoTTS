# mms-ify-nano (Keley-I Kallahan, 105,147 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Keley-I Kallahan** (`ify`), distilled from `facebook/mms-tts-ify` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `f823369338ee48defb20a956acd9b6b54a845ebf215ae9505bb469953994bc38` |
| `meta.json` | 1,104 | `1e52adf9e37b08da31c053c361927627d4f99b69f63f5ef1330ea1da91ad7d63` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 740 | `c8eb0bee54bbdc8e8efad39a8516edb7743585b688647b750ad3ef1177d0ae6a` |

## License & Attribution

Teacher model `facebook/mms-tts-ify` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ey heni imbiklag mu hu kabunyan et heni tuldah hu ang-ang tu." --voice ify-nano`.
