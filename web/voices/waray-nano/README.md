# Waray nano voice (`war-nano`)

A 165,243-parameter Waray front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-war`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,064 | `ddf25d1d1829ab4b1c4ce1e0d64b1d08450802da5bfe6cdd2bab033176e289d8` |
| `meta.json` | 854 | `81491e2906715d306386a32a8695ebe0f22c57ce1c948f9051fbd8d46887bab5` |
| `nano_q8_meta.h` | 6,409 | `53eb5364a99468a59daef060ec53c6dce3295c2dbfdd1499411df08f4edad0be` |
| `vocab.json` | 899 | `dda77ec0c037778a97da8efa69d4e1349238d96645dc7a4b3df433a1735dddba` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-war`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice war-nano`).
