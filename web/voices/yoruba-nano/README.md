# Yoruba nano voice (`yo-nano`)

A 165,317-parameter Yoruba front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-yor`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,368 | `a598b9b3b647e343da562d5b85e77da554fb4478b3a369342f867b5e2f228b5b` |
| `meta.json` | 855 | `85852f24db2101cf3cd6ab7c7dc09531d255c5286b949ee604f9e1ad37a8831f` |
| `nano_q8_meta.h` | 6,409 | `6c4c414d35d7dab78a0c6d8dca53a302420bddfe0f2380b48cb3d9382cc4fe7e` |
| `vocab.json` | 931 | `563644138f95faf5805b9cfbb80fd0da365505f68b2cde0ce8e616a253210d14` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-yor`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice yo-nano`).
