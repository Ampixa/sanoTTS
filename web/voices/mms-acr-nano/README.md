# mms-acr-nano (Achi, 105,665 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Achi** (`acr`), distilled from `facebook/mms-tts-acr` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,592 | `31497c1be3a5eef2aa8bfae9034d752387c7277f6f534cf0f0ce0dbea5f2e633` |
| `meta.json` | 1,104 | `cd8f581e1c40b284cbac719af6f09291a5fc96154ca4a2e193526b08bdfb01de` |
| `nano_q8_meta.h` | 6,405 | `7446fd4ddcbe392ba83f17495fe0512a8d1032d8e58353e3becedaa877a40b98` |
| `vocab.json` | 839 | `ac08c199d033edf6e886e442fa1a573f435197b570d457ba1cb434d4c9873a36` |

## License & Attribution

Teacher model `facebook/mms-tts-acr` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ma rike jela' kaki'ano xew cha' kayak kiq'ij." --voice acr-nano`.
