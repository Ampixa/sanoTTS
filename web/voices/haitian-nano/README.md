# Haitian Creole nano voice (`ht-nano`)

A 164,503-parameter Haitian Creole front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-hat`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,104 | `19455580a11cbd653e9fc25eb4516b3111a4fe6816ce4c6b92cfd5f3af9ebf6b` |
| `meta.json` | 856 | `84b6c6ad6b1bd0c882da0dec8e4707bc4f7e8c0d72de3e0387254901ef6a176c` |
| `nano_q8_meta.h` | 6,405 | `22b7beefba1522be7e7ac6e053ef7a2d0db4fb73dd1b11395424d9750f137da9` |
| `vocab.json` | 771 | `a07b681a5acc5c4c728f6685d5bd34d97cbac73b04a6ace59ff5e7b90ac8d776` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-hat`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice ht-nano`).
