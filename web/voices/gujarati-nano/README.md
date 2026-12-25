# Gujarati nano voice (`gu-nano`)

A 110,143-parameter Gujarati voice at 24 kHz. Piper 1.8 ids (`phoneme_type: espeak`, voice `gu`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `9faf0d60fe5aa8b8f224807e3961342cb67d8d2519e0f43e76fc0c57b56dfde0` |
| `front_q8.bin` | 99,216 | `105c4e0ffec480c9c53d670274d67b2b220bec81dc73e623048108645095ddf5` |
| `meta.json` | 793 | `fa151bba958473780a50b3ccf4d43ca436c81d14888550e0435ceb12f778a42a` |
| `nano_q8_meta.h` | 6,374 | `e83d5d1fa093ba5807a73000e30e113bb34dc4d68ab625fdb24a31eb5574c261` |
| `piper-phoneme-config.json` | 7,060 | `056138f67848530afde5aa781c5a8df655574a1d86710b380cfe62f81ebd3de2` |

## License & Attribution

Source dataset (OpenSLR 78 / Google Indic): CC-BY-SA-4.0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice gu-nano`).
