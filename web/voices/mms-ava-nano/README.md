# mms-ava-nano (Avaric, 105,665 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Avaric** (`ava`), distilled from `facebook/mms-tts-ava` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,592 | `e8a8517ae71250b37e02253bb0b0d2a4e13ca2ee14b3ca4a1395ce84a050c2b4` |
| `meta.json` | 1,104 | `16e352bdc94441453d4f076ead3bebbf2554c9f72cb52b0b5ea4231e7fa5e9cf` |
| `nano_q8_meta.h` | 6,405 | `7446fd4ddcbe392ba83f17495fe0512a8d1032d8e58353e3becedaa877a40b98` |
| `vocab.json` | 866 | `e0248ec83e94f68da2c6d5a86663cbba51bdede30fd454f46fced3a6dc8c2b63` |

## License & Attribution

Teacher model `facebook/mms-tts-ava` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Гьезул байбихьи уна хӀатта анцӀила лъабабилеб гӀасруялде щвезегӀан." --voice ava-nano`.
