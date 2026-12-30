# mms-pap-nano (Papiamento, 106,701 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Papiamento** (`pap`), distilled from `facebook/mms-tts-pap` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 186,736 | `f6535003a961a27b0ef5c7839696613c19b9047031aacc85fb945378d6c8f5c4` |
| `meta.json` | 1,104 | `c82e45dfdf1bd8245af4de141f1bb3d469bd79eb371319e8413fc4e8c743e1cf` |
| `nano_q8_meta.h` | 6,409 | `925086db4f0d790bf4518edf1ed6b59e8a86acb370eeb848a6da258bdadde7d0` |
| `vocab.json` | 1,025 | `989611faac720c05fb9924ae79e706ecfc4575d936fee40ff42d5357f3514324` |

## License & Attribution

Teacher model `facebook/mms-tts-pap` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Presente na e ocasion aki tabata tambe lider di MEP, sra." --voice pap-nano`.
