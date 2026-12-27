# Sango nano voice (`sg-nano`)

A 165,095-parameter Sango front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-sag`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,472 | `59d69f4234285e3b62216319798113de39b97cd9f7ab9bcba8d0937a9673e9ed` |
| `meta.json` | 854 | `aa456ab75ba38ac3c0bccd053ac4c689c4ed800752b557aa23531a92ad50d50d` |
| `nano_q8_meta.h` | 6,409 | `711b33e37492cd4223f74e7432c060bc6ea95ed5cf281d9f21ce9fd0d14aa664` |
| `vocab.json` | 881 | `6c20bc800ee1167f861f83a4eb465d581b009c14c295b48b3d2563c2f3adb3a1` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-sag`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice sg-nano`).
