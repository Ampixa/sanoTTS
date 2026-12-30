# mms-amk-nano (Ambai, 105,517 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Ambai** (`amk`), distilled from `facebook/mms-tts-amk` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,000 | `ed9cd20e2bc1e9f1d6dabd99b93172a4b7fefc756dc5aa4532168f82793afd12` |
| `meta.json` | 1,104 | `743883a7ae031faeafb151c4b49457b44069347d2c3b5ca1470de18976e76a17` |
| `nano_q8_meta.h` | 6,405 | `5c95b30ae5791be000eeb2781ae44089561772ca2d28a27848e3507aedb8dc74` |
| `vocab.json` | 807 | `3428367bbb26a579fd0c097d58a73be0cadb5917e6adb75f75fcb721f62ed7b9` |

## License & Attribution

Teacher model `facebook/mms-tts-amk` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Tuti Mariai nini dino dawingno Yesusi mano ahui we Kristusifoi ne." --voice amk-nano`.
