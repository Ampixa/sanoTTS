# mms-hlt-nano (Matu Chin, 104,999 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Matu Chin** (`hlt`), distilled from `facebook/mms-tts-hlt` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,920 | `f82fca85dc26b2d83f9aba550baa9b738f37526be83f62c858ecb60d077d6434` |
| `meta.json` | 1,104 | `5c13c8bd3ccef0c16d4cbf146ef3ffcf533d790bdec1e2924e76b69d10df9556` |
| `nano_q8_meta.h` | 6,401 | `ea752ff2e84877289aa461733dc0e33ec9771814cfabee407ebc87ad43d4658e` |
| `vocab.json` | 714 | `10a33036208d611ee1f0f537e008d70117435057d405dcfee751d43e87f43070` |

## License & Attribution

Teacher model `facebook/mms-tts-hlt` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "He tonghma ol, olka aka ya rhoek boeih taengah ka phong." --voice hlt-nano`.
