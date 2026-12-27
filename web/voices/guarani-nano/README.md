# Guaraní nano voice (`gn-nano`)

A 166,057-parameter Guaraní front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-grn`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 187,328 | `e59fe9d714c2f86c3de3535e190bb99cff354205df60b8b58b43256a48b86c90` |
| `meta.json` | 856 | `a2e4c129054e855f912696e75ee803e96e667c5f50109e94af23e0396c68bccc` |
| `nano_q8_meta.h` | 6,409 | `675ffdda45c5b245fa3d27a81af9a6104af6c6a455c175ebd33b2c58e8ce94f9` |
| `vocab.json` | 1,056 | `9b99874ff12b7e24b6f98c96e1fe20fcdf7bd2f36c2e32a62fd900e73345dda7` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-grn`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice gn-nano`).
