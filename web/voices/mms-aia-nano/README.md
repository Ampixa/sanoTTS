# mms-aia-nano (Arosi, 105,073 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Arosi** (`aia`), distilled from `facebook/mms-tts-aia` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,224 | `87908ee8fc7a880465d8d755585d99b4cac91d3950535e04b9c56659412edff4` |
| `meta.json` | 1,104 | `71337e9bdaab1bc3ad1066e263e69bd3a70d40f9553702842763712d8f7cda51` |
| `nano_q8_meta.h` | 6,401 | `659e11a1b839ab2270bb72e219bc4eb8f5c4abe91d3b8b2e79a2ac55085ff7ca` |
| `vocab.json` | 731 | `53e3095d5df65523bea680ed52326d4f1f43499afc6d446e284ce6d51c83438c` |

## License & Attribution

Teacher model `facebook/mms-tts-aia` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ia Meri inana Jisas, ra durua tanaa i mwane na atana 'ia Josep." --voice aia-nano`.
