# mms-grt-nano (Garo, 107,589 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Garo** (`grt`), distilled from `facebook/mms-tts-grt` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 190,288 | `0f1395f3db2fe9a772c4b5be10813c4a8d594a0ae502e447a2289b34f761a6f4` |
| `meta.json` | 1,104 | `9b5818f4116ac2baa2bcf95529cef0554f5b2504b2495e41233ba00f9412298e` |
| `nano_q8_meta.h` | 6,412 | `d12968cff928fb060501aae197cb129e66bd57ac74a6fd4546ffa4a6024bf31f` |
| `vocab.json` | 1,277 | `706f022041607b0cbd3f10fcbfe45e4e3c6ae8068529c1eb4a8e186e2f993086` |

## License & Attribution

Teacher model `facebook/mms-tts-grt` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "সেগিবা জেখো গালজক ইন্দাকগিবা মিচিকখো খিমগিবাবা থি·ল্লেকা।" --voice grt-nano`.
