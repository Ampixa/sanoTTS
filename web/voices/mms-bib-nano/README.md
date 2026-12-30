# mms-bib-nano (Bissa, 105,443 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Bissa** (`bib`), distilled from `facebook/mms-tts-bib` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,696 | `158c6f525fa0d91faa53ddd3c0dabf95e13178845c16706ba69c4b01c0e1efe5` |
| `meta.json` | 1,104 | `6db1b4398d301ff13b3a90b0b75344499e283bbec357635ce8f32b4b1c42ec10` |
| `nano_q8_meta.h` | 6,405 | `2a1e17776e480cef528d7eab1cc30ddab894dcb2ab1df3b041b64a4fa4a328e7` |
| `vocab.json` | 798 | `ce8487205918aa796715576999b3638a2f1e7756d8596ee6fe328dd004f40529` |

## License & Attribution

Teacher model `facebook/mms-tts-bib` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Lɛɛm bɩ, gʋaa bɩ gannɔ kan a gankʋyɛrɔ wɔɔ kɩ a bɔ kʋ zi." --voice bib-nano`.
