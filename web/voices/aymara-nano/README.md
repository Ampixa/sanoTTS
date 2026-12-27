# Aymara nano voice (`ay-nano`)

A 165,169-parameter Aymara front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-ayr`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,776 | `edc38860044173cc401c0e556f8c976677f9b2fb42e5e98f46a2afbcdba21d7a` |
| `meta.json` | 855 | `47d0cbb654a319f4a4c009234a1df20fcb5b42b6eeeccc7fd8da2f9521f70c51` |
| `nano_q8_meta.h` | 6,409 | `fd2e98e69f8888e9995ac6a8b352e22d20f17fc38506361356819c784130ef34` |
| `vocab.json` | 896 | `19ae8379f847b1613289ef0f71d46f7b8d8ac8a49ef87409064660b5360619b1` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-ayr`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice ay-nano`).
