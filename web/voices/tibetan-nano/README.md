# Tibetan nano voice (`bo-nano`)

A 166,575-parameter Tibetan front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-bod`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 189,392 | `840002bdd6e95cd39e233de8d82ec5c13cb902d18f3032f6adf7006737b49ad0` |
| `meta.json` | 856 | `4217019e9e312ba42b1ed406fbffba8f9ea991422503d53d4c3d14da9ea6f4e3` |
| `nano_q8_meta.h` | 6,410 | `69aa2ab12981355d3028a6475935d955862113e8a002a756f2fd11f43dac9c45` |
| `vocab.json` | 1,248 | `3c93e552e24f51c54f11663d37bfbce161b74fa8e459a449b7343621a072fc0d` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-bod`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice bo-nano`).
