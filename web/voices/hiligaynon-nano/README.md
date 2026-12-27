# Hiligaynon nano voice (`hil-nano`)

A 165,243-parameter Hiligaynon front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-hil`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,064 | `f397d45d44b7c7fdfce5793760c32cb4d864e7bf0c0f8119faabe5f60b135a94` |
| `meta.json` | 859 | `ddf4bd0fb289bd87874006af8730903f1ac64526feac27e15c34ab61d2b9365c` |
| `nano_q8_meta.h` | 6,409 | `53eb5364a99468a59daef060ec53c6dce3295c2dbfdd1499411df08f4edad0be` |
| `vocab.json` | 899 | `34e8a4d0315056f91fecf67b45c24fab0c0135bb2fdaed7094386ac6cdeb5235` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-hil`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice hil-nano`).
