# mms-dyi-nano (Djimini Senoufo, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Djimini Senoufo** (`dyi`), distilled from `facebook/mms-tts-dyi` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `e757dd398016aa0f0054baa8a7767ccc7abceef1dabf2b7819676e43692320fe` |
| `meta.json` | 1,104 | `86472b81a067c378c639f637b43d6fe5964740ec815bfe624692771f723febff` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 827 | `cc9770c731d8fa5d359d9c66272b5a7546c88a0963041ff61e30a81c0ec8503a` |

## License & Attribution

Teacher model `facebook/mms-tts-dyi` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Wunlunaŋa Dariyusi wìla yɔn sogomɔ sɛnrɛ nda yo" --voice dyi-nano`.
