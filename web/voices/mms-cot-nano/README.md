# mms-cot-nano (Caquinte, 106,035 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Caquinte** (`cot`), distilled from `facebook/mms-tts-cot` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,064 | `4ed0c938c7790dcf328d83e3d154c5ef431d33ccbad0e4ea1b67345ad678d6f4` |
| `meta.json` | 1,104 | `f278c3171d6fde073c1f8509402ea8e3fc250b16815131b6a73c5675a7679880` |
| `nano_q8_meta.h` | 6,409 | `53eb5364a99468a59daef060ec53c6dce3295c2dbfdd1499411df08f4edad0be` |
| `vocab.json` | 902 | `a4d53bc7d51984a1627a163ae93d02688a1770b0d99450b1da16383bed00f0e0` |

## License & Attribution

Teacher model `facebook/mms-tts-cot` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Iriraquea trestapojatsica caquintevorovaetaque." --voice cot-nano`.
