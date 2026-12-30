# mms-ahk-nano (Akha, 105,147 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Akha** (`ahk`), distilled from `facebook/mms-tts-ahk` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `934f3b5fcc5fbcdbc079584a81d6701693a3a1ce73a4912024f1e03398b10171` |
| `meta.json` | 1,104 | `e7abbbe5fac80541eb91d8ca80bd42ec24a346703edbdbfca84afc6a915831ea` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 743 | `0656579d7a381f168d808f8a99eb45b13401ee2ee79d94ccaed13cee59cd6a79` |

## License & Attribution

Teacher model `facebook/mms-tts-ahk` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ka li ngaˬ-euˬ la ̭ k'oeˇ deh ̭ lu ̭-eu jeˬ pyeu ̭-eu ma." --voice ahk-nano`.
