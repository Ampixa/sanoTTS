# Acehnese nano voice (`ace-nano`)

A 165,243-parameter Acehnese front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-ace`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,064 | `793352bcc1e2b67ce0a275e1f23e967d016c5cb604e259884f7aac7c6f8f8359` |
| `meta.json` | 857 | `e0ac43e9f5d1d5a011fe7b3f347f3d78eefe54db1ac7f9693b49c29b6f28c6a9` |
| `nano_q8_meta.h` | 6,409 | `53eb5364a99468a59daef060ec53c6dce3295c2dbfdd1499411df08f4edad0be` |
| `vocab.json` | 903 | `0c957b72fe2505501dc67b34adadd2ffc1a64db4f1fa758bbe70ce0d57772938` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-ace`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice ace-nano`).
