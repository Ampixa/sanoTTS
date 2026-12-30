# mms-djk-nano (Eastern Maroon Creole, 105,147 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Eastern Maroon Creole** (`djk`), distilled from `facebook/mms-tts-djk` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `d707c956732f525f9b1146ad4c6c8a2f6d174cc3876125c0b58191df985ee7ae` |
| `meta.json` | 1,104 | `203abe43bd187b50996806a07132f5f34e07bd05a5b380d649533ef9d2ef9e6e` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 741 | `3d759b7675ea2085cf5ad40f6d5907f6ba16a60396f6ea12c9338583d6aa456a` |

## License & Attribution

Teacher model `facebook/mms-tts-djk` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ne di a kon, ne mi anga den taa apaiti bosikopuman yee a taki fi en." --voice djk-nano`.
