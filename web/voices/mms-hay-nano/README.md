# mms-hay-nano (Haya, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Haya** (`hay`), distilled from `facebook/mms-tts-hay` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `c522f27924d4135d6780d2fbbb87701e5ec1f98a76cef81066a701774a07b43f` |
| `meta.json` | 1,104 | `45a39f9e6dd578be412711934645dd331ca885530827bf40712c5870c8df0ea6` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 818 | `34d75df06586cf17627317df46afb13aaba1adb5b3549d768329fbd6fe98a2b2` |

## License & Attribution

Teacher model `facebook/mms-tts-hay` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "2 Abegesibwa ba Lisitira na Ikonio bakaba nibamugambage." --voice hay-nano`.
