# mms-udm-nano (Udmurt, 106,035 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Udmurt** (`udm`), distilled from `facebook/mms-tts-udm` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,064 | `34b6129b0ccf0d9ec5bc0e8dfcb116571520e190992b19ff3b0db85f5d4f8681` |
| `meta.json` | 1,104 | `bbb1fbbcf32c513bdc5faa4011cbae1f9bc811ee9dae21c09213bdc1d3f92e1b` |
| `nano_q8_meta.h` | 6,409 | `53eb5364a99468a59daef060ec53c6dce3295c2dbfdd1499411df08f4edad0be` |
| `vocab.json` | 936 | `0f79a161d9e4b3a385d563284035d544762c43172cbfad97b12aa3d6926c937e` |

## License & Attribution

Teacher model `facebook/mms-tts-udm` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Азьланьтӥськом шаерысьтымы сӥё-дано артистъёслэн семьяенызы тодматсконмес." --voice udm-nano`.
