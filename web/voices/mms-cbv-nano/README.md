# mms-cbv-nano (Cacua, 106,405 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Cacua** (`cbv`), distilled from `facebook/mms-tts-cbv` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,552 | `f21f2e93908e0c17912431e1646d330522064cd56a84bb0880d592ae0117f274` |
| `meta.json` | 1,104 | `fc8deac833b5c5391868ad77ed5328eef74aaa2698ec548929c223ec4d4e9b92` |
| `nano_q8_meta.h` | 6,409 | `54d61ef714537d9697b7b8dac140a6f6c1dccfab4c86d165a201cc973dd6a015` |
| `vocab.json` | 979 | `1dd099506a7e334a67d8d99bcccab01f98d7de7ed55b06e87af1640940b0f1f7` |

## License & Attribution

Teacher model `facebook/mms-tts-cbv` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Nihat ñi yéej chãjíhat jenah joyátdihbʉt ñi cádahaá." --voice cbv-nano`.
