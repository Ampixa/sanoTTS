# Fula nano voice (`ff-nano`)

A 165,169-parameter Fula front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-ful`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,776 | `ee952d8b4f64c66b74e565aaf09c3f959b023afa3f68baa563378b958afe2e71` |
| `meta.json` | 853 | `d1210404dc5397d63a3144036d02c1033e43b4bbef4bed613e5b79bf063f6e8d` |
| `nano_q8_meta.h` | 6,409 | `fd2e98e69f8888e9995ac6a8b352e22d20f17fc38506361356819c784130ef34` |
| `vocab.json` | 891 | `1ed5a421c65dcddf14030d1bc7ad9d43318eda79a68e1242387c09e071a0355d` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-ful`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice ff-nano`).
