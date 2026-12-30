# mms-chz-nano (Ozumacín Chinantec, 106,701 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Ozumacín Chinantec** (`chz`), distilled from `facebook/mms-tts-chz` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 186,736 | `a87a0661bfc44bc9cc3930c1d2c6b63f40e6f977f7bce4e18cfbb7eea4473599` |
| `meta.json` | 1,104 | `960acdf686cdfc665331a40fc19ce632fbc1108bd17893d0aa18e58429585148` |
| `nano_q8_meta.h` | 6,409 | `925086db4f0d790bf4518edf1ed6b59e8a86acb370eeb848a6da258bdadde7d0` |
| `vocab.json` | 1,041 | `805360c038f4af084b801782ac9489060291c3585f6ef94773cb4bb78eccd95e` |

## License & Attribution

Teacher model `facebook/mms-tts-chz` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Jwë̱ë̱ꜘ griego hi̱ˉ maˊ hnaahˉ Dio gaꜙhe̱e̱hˉ." --voice chz-nano`.
