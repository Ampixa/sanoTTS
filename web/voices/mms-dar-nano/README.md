# mms-dar-nano (Dargwa, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Dargwa** (`dar`), distilled from `facebook/mms-tts-dar` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `20337c1f27b4ac09b5285b6f004414cb090c10eb843d5a4f699d93197b283f33` |
| `meta.json` | 1,104 | `6853d78795b69593cbadd907e5a3510c7affc603644ad1e92137db4bcda0c8a9` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 851 | `68f23e1f16f0360066ffd372f6ab7b860256a13d2d524072ab8a4d7710f14245` |

## License & Attribution

Teacher model `facebook/mms-tts-dar` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Илини чебиахъули саби хъалибаргунала ургабси ванадешра." --voice dar-nano`.
