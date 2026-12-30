# mms-bkd-nano (Binukid, 106,035 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Binukid** (`bkd`), distilled from `facebook/mms-tts-bkd` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,064 | `8742f12c7da94c75d9dd1adc6d48e6222c700fe5345d030c7cef390b35117f3e` |
| `meta.json` | 1,104 | `731f7bf9115f212b0b28b304dae3c7e5c2468ac4e323055e0528994798b8714d` |
| `nano_q8_meta.h` | 6,409 | `53eb5364a99468a59daef060ec53c6dce3295c2dbfdd1499411df08f4edad0be` |
| `vocab.json` | 900 | `95bfd3fb0dd3c63ba7c763f4e5d1bd1645dde7806c785dff40d13562265d26ec` |

## License & Attribution

Teacher model `facebook/mms-tts-bkd` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Kagi hi Jesus “Sa paglikù ku harì agkatun-an iling hu takaw." --voice bkd-nano`.
