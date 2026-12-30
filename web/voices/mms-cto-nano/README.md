# mms-cto-nano (Emberá-Catío, 106,035 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Emberá-Catío** (`cto`), distilled from `facebook/mms-tts-cto` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,064 | `8fe0dd3e2f386ea26d6932ec6ea195fbebdf452a33a1dcf7eb89e9f52ef4dcf2` |
| `meta.json` | 1,104 | `2dfcf3c1d5dc15a3fdddcacf5febf2f2840cc9acc90ad76e7e7faa5de0b5e3aa` |
| `nano_q8_meta.h` | 6,409 | `53eb5364a99468a59daef060ec53c6dce3295c2dbfdd1499411df08f4edad0be` |
| `vocab.json` | 910 | `e1786dbc8ecf62fe86f0c954294e988bda0bb435aa802ccca1d05ff88071655a` |

## License & Attribution

Teacher model `facebook/mms-tts-cto` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Maʉ̃ra ara oseabʉ wãrĩnu Daizeze bed’earadebemaba jarabʉ obʉde." --voice cto-nano`.
