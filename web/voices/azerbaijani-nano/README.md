# Azerbaijani nano voice (`az-nano`)

A 165,243-parameter Azerbaijani front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-azj-script_latin`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,064 | `6861077e3846349895e27296515cd80a5d8ad75cb06f739f217fc4173cb3cd46` |
| `meta.json` | 860 | `d83803b3f51aa38fe2eee7beb3dfc816c5dcf2a4a07ef8ff5b3a41e4e2561103` |
| `nano_q8_meta.h` | 6,409 | `53eb5364a99468a59daef060ec53c6dce3295c2dbfdd1499411df08f4edad0be` |
| `vocab.json` | 932 | `2c507dc30093ec871a8dc2ab3fe086d60c3de7f0e43453d55609c226adf12b60` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-azj-script_latin`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice az-nano`).
