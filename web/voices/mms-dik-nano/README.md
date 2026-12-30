# mms-dik-nano (Southwestern Dinka, 105,369 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Southwestern Dinka** (`dik`), distilled from `facebook/mms-tts-dik` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,408 | `25d8117565a7a398389aaa66f8ac071b9d9818022056dc142201d3f295bf6b9c` |
| `meta.json` | 1,104 | `9f56b3f32364cf1a9a69eff6e1bd2256804630d8a54036e15dfe24e257c21e7d` |
| `nano_q8_meta.h` | 6,405 | `83f061f1df48ea6fbca9d7b513eab3f888f52b9ea927f4dc599852d06ba1cf8d` |
| `vocab.json` | 788 | `1e8b1cc9dfffcdef3c02bdd685367203493fef6b6852d5d1de98796a85783f62` |

## License & Attribution

Teacher model `facebook/mms-tts-dik` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Kɔn kä cike gät në waragɛk yic deetic ku ba jal thaany" --voice dik-nano`.
