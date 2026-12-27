# Somali nano voice (`so-nano`)

A 164,133-parameter Somali front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-som`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,632 | `d6df4d34e38ea6230b3f7823e42295d9fda7ea33861caf6ce4b4d7178478271c` |
| `meta.json` | 855 | `5b96decf8d50836d1a7c733257ef82c79d75641f372c205a182edfc8285f025e` |
| `nano_q8_meta.h` | 6,401 | `537a8399f8846ea8155f2c0f9f485efb7cf0d12e5e1587075c57b2228b1a5563` |
| `vocab.json` | 701 | `a18f2707e42537cbb02bd7333f3cdebc4f4d835dbd3b9807643da39517db6837` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-som`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice so-nano`).
