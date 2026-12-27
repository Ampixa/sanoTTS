# Cebuano nano voice (`ceb-nano`)

A 165,169-parameter Cebuano front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-ceb`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,776 | `2889a6d4f6a10f1b9ff304f7dc7ae33b1e5edc3b57f701d1fb0b3a50d9c203dc` |
| `meta.json` | 856 | `0d11d8e562e08d5c091843ef53bdb40eef838c1851dc75d8c9998893442bf17d` |
| `nano_q8_meta.h` | 6,409 | `fd2e98e69f8888e9995ac6a8b352e22d20f17fc38506361356819c784130ef34` |
| `vocab.json` | 885 | `971e4c32a9b670d89ef805a7d356edf0b22f75b92d85fbb183eed50a68bdd0f0` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-ceb`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice ceb-nano`).
