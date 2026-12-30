# mms-izz-nano (Izii, 106,479 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Izii** (`izz`), distilled from `facebook/mms-tts-izz` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,840 | `625dafcf3832d6248ea62a35f19a26ca576dbbda9566176c6df594da2f28cc65` |
| `meta.json` | 1,104 | `6620aea054baf5cff869eab0de65e73b6f35d2a314466bbfadfcea720592bda3` |
| `nano_q8_meta.h` | 6,409 | `fa40a4c034d1ccc70d7cf81b1b17dfd64ff07c43f9b14b787cb6ac476f9eabbc` |
| `vocab.json` | 998 | `a32f2a68e4f76b911dfe9a33c840513a2f2cfb967b58b20913673cb08793b5fb` |

## License & Attribution

Teacher model `facebook/mms-tts-izz` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Unu pfuje-kpọekwapho nụ Chileke gẹ Unme-dụ-Nsọ edu unu." --voice izz-nano`.
