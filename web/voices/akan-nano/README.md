# Akan nano voice (`ak-nano`)

A 164,355-parameter Akan front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-aka`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `f412d03f2aa75968825b83f273fac0813ca5498cc870d306061265fbd160b9a2` |
| `meta.json` | 853 | `a5dc2b5df017595b2fdb6cffd8f35d386a4cad71e598be22e39cbc6bfa525112` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 744 | `20e2a2163d7bdcbbcdf9c515199ccfc3c988f3bd67ecc77620a37f5bf8b63174` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-aka`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice ak-nano`).
