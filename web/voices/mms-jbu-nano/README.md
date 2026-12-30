# mms-jbu-nano (Jukun Takum, 106,479 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Jukun Takum** (`jbu`), distilled from `facebook/mms-tts-jbu` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,840 | `b607502bf5cd44ae2d20ad3aceabf59b12cc89b60d5924ccac8ebb859adcd9b1` |
| `meta.json` | 1,104 | `2626e8b9c1687edd492f4b28d128a8237ae2251e975ae9a547b5129961055e9b` |
| `nano_q8_meta.h` | 6,409 | `fa40a4c034d1ccc70d7cf81b1b17dfd64ff07c43f9b14b787cb6ac476f9eabbc` |
| `vocab.json` | 994 | `186f8f06b33e66149473b79d7f7f7868b0c52143669a911bd429b5d44f7f723b` |

## License & Attribution

Teacher model `facebook/mms-tts-jbu` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "3 Ki cin waa ko Yesu Kiristi ba dia ma tsaa abu waa ku fo vya dia ba." --voice jbu-nano`.
