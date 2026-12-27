# Bashkir nano voice (`ba-nano`)

A 165,613-parameter Bashkir front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-bak`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,552 | `8b16ae16a778689bd2217e9bef9ae1a33b9c83c5943838b3d9c55bd8e7e48821` |
| `meta.json` | 856 | `38ed201b6acee9e11e3b7099f04332a40aecf1b3fac255e572cbddf3e084f50e` |
| `nano_q8_meta.h` | 6,409 | `54d61ef714537d9697b7b8dac140a6f6c1dccfab4c86d165a201cc973dd6a015` |
| `vocab.json` | 1,003 | `c0d84dd79628267b13eafb20f5803199d98bcf456425900bd90eecc35ba307e7` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-bak`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice ba-nano`).
