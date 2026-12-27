# Malagasy nano voice (`mg-nano`)

A 164,355-parameter Malagasy front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-mlg`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `2909f2d6a64b92a86aee685da48e500051402000ec91a629092caf12711df45c` |
| `meta.json` | 857 | `d0564fa9127fe5679c36735e98ce68d529f24af5256310e50ac4c739ea65969a` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 746 | `d9492ce3407b767b5c14d4cf58d47e117968c6e795e8ba0bea5bf698151400da` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-mlg`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice mg-nano`).
