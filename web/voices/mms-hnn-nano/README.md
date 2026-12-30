# mms-hnn-nano (Hanunoo, 104,481 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Hanunoo** (`hnn`), distilled from `facebook/mms-tts-hnn` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 177,856 | `833d15e0984e201e6a615edf54ee2aaf095abe87333331b7c713217b22530554` |
| `meta.json` | 1,104 | `e335e154e862923057d2230429701098b6e2ebad9bc53ba30a27dec1abef458c` |
| `nano_q8_meta.h` | 6,401 | `37d3747d4c91b3884d6064b2f9f9f0db075c5e91e87902e868be2b96cce4fa10` |
| `vocab.json` | 623 | `6d741464bc2462d4268ce41e468d7b45ce974db522f1f5e5093c15d6ca0ccbd2` |

## License & Attribution

Teacher model `facebook/mms-tts-hnn` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Kay anak maan ni Dabid si Sulumun sa kay asawa ni Uryas pag babayi." --voice hnn-nano`.
