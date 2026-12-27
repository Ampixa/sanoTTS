# Dyula nano voice (`dyu-nano`)

A 164,503-parameter Dyula front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-dyu`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,104 | `2d567c5678516bb2391dc3306044b485fb86b41fbb5539630a7e0b8d561710e2` |
| `meta.json` | 854 | `a9bb65396477f7489657fd6194b1b00d69c4aac7a95ca73fa0bb44aef80db2c7` |
| `nano_q8_meta.h` | 6,405 | `22b7beefba1522be7e7ac6e053ef7a2d0db4fb73dd1b11395424d9750f137da9` |
| `vocab.json` | 770 | `aa4679d1ae438c95427cef48b4fc4f4171115d5f36531b4d08e5bc1e4f4da6ee` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-dyu`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice dyu-nano`).
