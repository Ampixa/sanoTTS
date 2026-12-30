# mms-bqc-nano (Boko (Benin), 106,405 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Boko (Benin)** (`bqc`), distilled from `facebook/mms-tts-bqc` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,552 | `add31bc4bd410e55ea9c69845e89dd2c752c011c24ce74d8c08c85e680ae975b` |
| `meta.json` | 1,104 | `545f3a5a3d6a2805c94566bbd67ecf5db8fb18b86822e9b5b48f564f69dd9f7f` |
| `nano_q8_meta.h` | 6,409 | `54d61ef714537d9697b7b8dac140a6f6c1dccfab4c86d165a201cc973dd6a015` |
| `vocab.json` | 987 | `4fb8a25afd40e6fdd645e9145d166713d3ad945eb00c96e034abad38da7f0dbb` |

## License & Attribution

Teacher model `facebook/mms-tts-bqc` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Zia maa'i kɛ́wa má ń na Isailiↄnɛ ń ↄzĩ aa ń dɛdɛɛ." --voice bqc-nano`.
