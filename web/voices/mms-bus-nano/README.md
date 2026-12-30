# mms-bus-nano (Bokobaru, 106,479 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Bokobaru** (`bus`), distilled from `facebook/mms-tts-bus` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,840 | `bee2e28d905b9c7e164cdb8c8a6f79a5d981dd7fdfc8572b258625b0a5512a4d` |
| `meta.json` | 1,104 | `816c638204d77332f423ad8805eabc85045b43ebe254aa07108ff681e81f843c` |
| `nano_q8_meta.h` | 6,409 | `fa40a4c034d1ccc70d7cf81b1b17dfd64ff07c43f9b14b787cb6ac476f9eabbc` |
| `vocab.json` | 998 | `fab55ffc47c0f20d07d1ca797a7d59b992803d430f5f853fc1d292386f16bca7` |

## License & Attribution

Teacher model `facebook/mms-tts-bus` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Gurↄↄ pì é ń kpata ń píngi, aↄ̃ kãsãa ke aↄ̃ ↄnɛ é gↄ̃ro." --voice bus-nano`.
