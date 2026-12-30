# mms-cfm-nano (Falam Chin, 105,443 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Falam Chin** (`cfm`), distilled from `facebook/mms-tts-cfm` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,696 | `6ef002220c8f980c60c622b45150de9a08418bd2d62406130e66220423e5f40e` |
| `meta.json` | 1,104 | `efb2c69faa4e590056c8622da08b04711f78b80fd0946c972828a64f4a6e78c9` |
| `nano_q8_meta.h` | 6,405 | `2a1e17776e480cef528d7eab1cc30ddab894dcb2ab1df3b041b64a4fa4a328e7` |
| `vocab.json` | 794 | `51af7246972e6c44d40373dbebcdfde88d7e61e45a5b3d87dbcc20b8edd9a150` |

## License & Attribution

Teacher model `facebook/mms-tts-cfm` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Curuangah Kawlpawl cun Ne Win hnenah lungkimlonak thu an thlen." --voice cfm-nano`.
