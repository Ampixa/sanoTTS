# Ilocano nano voice (`ilo-nano`)

A 165,169-parameter Ilocano front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-ilo`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,776 | `486bfb860f54c26e06e6a7c748455ee829c7a846ae561250e6620224859b3031` |
| `meta.json` | 856 | `232399e1f4837f4ba19ad5d5d9a971826fe70686ba87495e165e6aed45629996` |
| `nano_q8_meta.h` | 6,409 | `fd2e98e69f8888e9995ac6a8b352e22d20f17fc38506361356819c784130ef34` |
| `vocab.json` | 885 | `aba45060f53427ad986afecd624e40d7431fc78f27f0b9988ddf1fbcec9494b2` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-ilo`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice ilo-nano`).
