# mms-bnp-nano (Bola, 105,443 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Bola** (`bnp`), distilled from `facebook/mms-tts-bnp` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,696 | `61e2fa29e5af06095acd22b4c5af4c8956d14482ccff05b336ac7e02744b7d62` |
| `meta.json` | 1,104 | `0f1bd2ad3f676c659fa845d8c226367f6de2190e2ff1413b71d113b84964f08f` |
| `nano_q8_meta.h` | 6,405 | `2a1e17776e480cef528d7eab1cc30ddab894dcb2ab1df3b041b64a4fa4a328e7` |
| `vocab.json` | 793 | `ee1fbc882f093e8fed315012635ad318c4331d91bf16244c33c81b69ac525c48` |

## License & Attribution

Teacher model `facebook/mms-tts-bnp` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "1 A bakovi tara i made na tanga dagi e Sisaria, a rana e Kornelius." --voice bnp-nano`.
