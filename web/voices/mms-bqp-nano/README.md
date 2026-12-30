# mms-bqp-nano (Busa, 107,219 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Busa** (`bqp`), distilled from `facebook/mms-tts-bqp` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 188,800 | `96fa5feb21c0921a04bb4835056ee1d6f499da876d4c1e60985165cabf236c5f` |
| `meta.json` | 1,104 | `1054e5d7b6eb1b190b37be2f51871b8c0b072daf2fe1441bfcda853a333b4f3c` |
| `nano_q8_meta.h` | 6,409 | `d69f8cbc3129b2b0ed72de59df95f25ed8f30cb3d2f63e7ee75791c6e1225903` |
| `vocab.json` | 1,128 | `1c926725853f5a47cf3020a00e3ab67e710b0dd88f0edfef6a5926bd30fb2923` |

## License & Attribution

Teacher model `facebook/mms-tts-bqp` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "10 Yã kũ à gↄ̃̀n dí: Àgↄ̃ gbãna Dikiri gũn kũ a iko gbãna zↄ̃kↄ̃ↄo." --voice bqp-nano`.
