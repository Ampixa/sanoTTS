# mms-new-nano (Newari (Nepal Bhasa), 107,663 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Newari (Nepal Bhasa)** (`new`), distilled from `facebook/mms-tts-new` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 190,576 | `867e4a4f313e0211abbafc812db693e1ef885f23bc5c234ec0dd4f674e7e54c4` |
| `meta.json` | 1,104 | `e503269dd0764f6357fc0371ae0e71c91d910c229bec355ef5bdd2e1ad1dc86f` |
| `nano_q8_meta.h` | 6,412 | `f8c02f90913570dc736bde07624a6881234ab01bf2be5ee57d11dabf5ab0ce86` |
| `vocab.json` | 1,302 | `295ca04b3b9a70a7e8ee0c09eac7251b52c13f66dafaf130acf5ffa1ea112a1f` |

## License & Attribution

Teacher model `facebook/mms-tts-new` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "सत्ताय् केन्द्रीत जूगुलिं सार्वभौम संविधानसभा विघटन जूगु : राष्ट्रपति" --voice new-nano`.
