# mms-eza-nano (Ezaa, 106,257 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Ezaa** (`eza`), distilled from `facebook/mms-tts-eza` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,960 | `0292e607a9a97206f42248c0fc5201e17cb7114643f252cc64673650f38e58ac` |
| `meta.json` | 1,104 | `f9658ab3bd0776f2457422baaf1054fc7d415d63138a494fb839beb5702fe80d` |
| `nano_q8_meta.h` | 6,409 | `e946c998eb93117882d6d57485256394dd351c4f864f76abc0eb738e579d5dcb` |
| `vocab.json` | 955 | `e577f16532a3022b7934bd540c7887896d0b6a5197d1f6687f316dbe9a986089` |

## License & Attribution

Teacher model `facebook/mms-tts-eza` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Unu nọdulekwawho l’ẹka Ume-Dụ-Nsọ kfuje nụ Chileke nteke nteke." --voice eza-nano`.
