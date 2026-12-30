# mms-mhr-nano (Eastern Mari, 106,035 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Eastern Mari** (`mhr`), distilled from `facebook/mms-tts-mhr` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,064 | `95ab04eb80fbdd13d942d6197631880caf643a330831f42e2123d6b962b91619` |
| `meta.json` | 1,104 | `fcdbee59d96f0d31d0dd3eaf060c327510782e0a3ca779d51049d5373e5964dd` |
| `nano_q8_meta.h` | 6,409 | `53eb5364a99468a59daef060ec53c6dce3295c2dbfdd1499411df08f4edad0be` |
| `vocab.json` | 933 | `4f13609e03be1c20f95aa64f8ea303ca19f025543b83358084adc5b04de5ca8f` |

## License & Attribution

Teacher model `facebook/mms-tts-mhr` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Лач тиде тасмамак спортсмен-влак икте весыжын кӱрлын налшаш улыт." --voice mhr-nano`.
