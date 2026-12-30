# mms-geb-nano (Kire, 105,443 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kire** (`geb`), distilled from `facebook/mms-tts-geb` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,696 | `999f95d4e9afaae2d4b2d42de030f8396bd76e530d63ace004258b145ff134d0` |
| `meta.json` | 1,104 | `5892539445a20685fd3d38eb53942256736d434f9344bf03ce838302c1ed4a7c` |
| `nano_q8_meta.h` | 6,405 | `2a1e17776e480cef528d7eab1cc30ddab894dcb2ab1df3b041b64a4fa4a328e7` |
| `vocab.json` | 795 | `70f6261efce08e6a808e65c7920cbbbf25f1d9afa23ef21ddeed9b29222832fd` |

## License & Attribution

Teacher model `facebook/mms-tts-geb` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Nza ntigem wom mba buni ga suanga tuk fhuvara." --voice geb-nano`.
