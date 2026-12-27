# Chichewa nano voice (`ny-nano`)

A 165,021-parameter Chichewa front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-nya`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,184 | `ec1a0634d38c74432c3cc59f3e2d8cd956600682c89470f6e1036eee9d7fb18e` |
| `meta.json` | 857 | `474ae9bcfd3df74214668fb35fa5f3a7e21206fa647305e11ca1bf54e2334031` |
| `nano_q8_meta.h` | 6,408 | `8e34199a7440819656cd8ebd360e029e266842fd3c82159e12f32f1f2b3f20cb` |
| `vocab.json` | 858 | `761f83bf74d869ce6ef4f9ae0fc7734ab8663fa9cd53b73c71017e25e0f0bf77` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-nya`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice ny-nano`).
