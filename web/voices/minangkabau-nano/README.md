# Minangkabau nano voice (`min-nano`)

A 164,725-parameter Minangkabau front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-min`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,000 | `030004ef6b9e289c2263837f88d390e2404d6d811b02e7d59e43e47fdc454a0c` |
| `meta.json` | 860 | `d73d9a28ef5aa3c95227eac688aece228484c6265f2c42be59407c3255aee55e` |
| `nano_q8_meta.h` | 6,405 | `5c95b30ae5791be000eeb2781ae44089561772ca2d28a27848e3507aedb8dc74` |
| `vocab.json` | 807 | `b374f93e82c7329a964d1f1a89087dd44a88fb4a3841fe6daaf07b8636c4f95d` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-min`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice min-nano`).
