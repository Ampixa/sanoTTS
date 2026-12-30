# mms-cnt-nano (Tepetotutla Chinantec, 106,257 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Tepetotutla Chinantec** (`cnt`), distilled from `facebook/mms-tts-cnt` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,960 | `e9a90503c4845f81430cbbc7891b58e1c22baabfb894b99a59e758ac82e18e3e` |
| `meta.json` | 1,104 | `36289a0d9b49a253c5251f6496ffa1805859c9d0aa686664dffd3b0d6784ba5d` |
| `nano_q8_meta.h` | 6,409 | `e946c998eb93117882d6d57485256394dd351c4f864f76abc0eb738e579d5dcb` |
| `vocab.json` | 946 | `185fc8fcc7b5f8c7d9309154d6c8c6286b620254c6f261aeb80e929004bd24e3` |

## License & Attribution

Teacher model `facebook/mms-tts-cnt` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Download the FREE Bible.is app for your iPhone, iPad, or Android device.View in the" --voice cnt-nano`.
