# Lao nano voice (`lo-nano`)

A 165,909-parameter Lao front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-lao`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 186,736 | `f71bbb235620e004a05778b620e25891c5443d1319f91f43c6728743ddd025c1` |
| `meta.json` | 852 | `7225c92856836ab4c5b31c57e78aed24b7fed20bf098069d4341682179cb2cf8` |
| `nano_q8_meta.h` | 6,409 | `925086db4f0d790bf4518edf1ed6b59e8a86acb370eeb848a6da258bdadde7d0` |
| `vocab.json` | 1,107 | `62dc9367a8d2f160f470fa5266200703522516edfa2e184e76f79614e5ae1481` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-lao`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice lo-nano`).
