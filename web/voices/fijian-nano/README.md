# Fijian nano voice (`fj-nano`)

A 164,799-parameter Fijian front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-fij`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `993dba08596d40c82993e07a0f6c96b02412d9fd8360661e1204327749f769f4` |
| `meta.json` | 855 | `9ce8c93f88cd71bc4c04da25c8da2715a71272745ecaa4be2ef9ea658e5788d1` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 822 | `1e006f1af7b270203acaa6d446bb7319fe0f63cfa23e95fd8ff8280bc81446c7` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-fij`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice fj-nano`).
