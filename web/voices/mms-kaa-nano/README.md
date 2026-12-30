# mms-kaa-nano (Kara-Kalpak, 106,405 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kara-Kalpak** (`kaa`), distilled from `facebook/mms-tts-kaa` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,552 | `ec6c5801a960e57d21029b17a653f2e9a9fa214796b11ce3e94d2c50c8011b2b` |
| `meta.json` | 1,104 | `087ffbf2b3964011a647731f7e0dab742e0beddd01215354c9f901d499ac5234` |
| `nano_q8_meta.h` | 6,409 | `54d61ef714537d9697b7b8dac140a6f6c1dccfab4c86d165a201cc973dd6a015` |
| `vocab.json` | 1,006 | `efe8d0188e9a47a18fce314bc045dc1645a736ff8047d44c4b20c3208ede59eb` |

## License & Attribution

Teacher model `facebook/mms-tts-kaa` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Даўыт пенен бурын Урияның жубайы болған ҳаялдан Сулайман туўылды." --voice kaa-nano`.
