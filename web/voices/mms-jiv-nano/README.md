# mms-jiv-nano (Shuar, 104,851 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Shuar** (`jiv`), distilled from `facebook/mms-tts-jiv` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,328 | `c84814468e7823127f4fe75e33b3df32a30be70dc21277aeffc97650f63fbdcd` |
| `meta.json` | 1,104 | `9547c35ba76fec9d2ca2b587b6c52f43738e004630cfb8668a5b3f2787012a3d` |
| `nano_q8_meta.h` | 6,401 | `61551fc89c470b5e085f9861cc65010fd5fe0ca4779219f99ed15be94fce2e94` |
| `vocab.json` | 696 | `c733b141fdb9c9bbd7a203d60b9997f583a8fd726cbc0781496b440f3f0448d1` |

## License & Attribution

Teacher model `facebook/mms-tts-jiv` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Tuma asamtai nukap aents tuakar, jú chichaman yajá nunka." --voice jiv-nano`.
