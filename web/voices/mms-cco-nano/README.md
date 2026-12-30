# mms-cco-nano (Comaltepec Chinantec, 106,405 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Comaltepec Chinantec** (`cco`), distilled from `facebook/mms-tts-cco` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,552 | `4f321d5d740c7cd0d745a074e469d0b4d5a6dee4af445454681f522999f30714` |
| `meta.json` | 1,104 | `a50a73fce662b89eff8e6a4846944d8a18353b5febf4583831824e7dac2f5fd9` |
| `nano_q8_meta.h` | 6,409 | `54d61ef714537d9697b7b8dac140a6f6c1dccfab4c86d165a201cc973dd6a015` |
| `vocab.json` | 981 | `2f04a6ef4c8d2db0ded0f5d2c83bedb3b0a644bd281585cd5f5d6c035a123386` |

## License & Attribution

Teacher model `facebook/mms-tts-cco` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Jo̱ i̱ dseaˋ íbˋ i̱ siiˋ Jesús i̱ seengˋ fɨˊ Nazaret i̱ lɨ́ɨngˊ jó̱o̱ˊ Séˆ." --voice cco-nano`.
