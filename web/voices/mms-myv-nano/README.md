# mms-myv-nano (Erzya, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Erzya** (`myv`), distilled from `facebook/mms-tts-myv` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `eb5f55a0c22f165898f9b30a68298496314c026745a2c3f926cc4800a4591a5d` |
| `meta.json` | 1,104 | `d6b6f28bb4f978bfbf5b11d0a63f0ff07af4221194c710641ef7ef267165fbdc` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 852 | `cdc68f148aaea1f70bc429df42bd5b9e43f464cd0a4ae8780a8a0eaedcdaf4ea` |

## License & Attribution

Teacher model `facebook/mms-tts-myv` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ушоды цециявтомо аштемковсто саезь умарьковонь видс." --voice myv-nano`.
