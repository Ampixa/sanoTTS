# mms-gor-nano (Gorontalo, 104,925 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Gorontalo** (`gor`), distilled from `facebook/mms-tts-gor` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,632 | `d15ba4c0c132c6db0085a7aad8ec439a420f7da50b8de3fd61644004e118e782` |
| `meta.json` | 1,104 | `9e57d8e4888bea08f4ba744e7a5b8dd2fe5cbda2d73390e1905a7c080e440249` |
| `nano_q8_meta.h` | 6,401 | `537a8399f8846ea8155f2c0f9f485efb7cf0d12e5e1587075c57b2228b1a5563` |
| `vocab.json` | 701 | `39a5a5d052f7c0b61c997b6a8265d7e4d38583910b40d033ffca6a23b1486f2a` |

## License & Attribution

Teacher model `facebook/mms-tts-gor` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ti nabi Dawud tilumumula tou ti nabi Musa ma lohihewo yilate." --voice gor-nano`.
