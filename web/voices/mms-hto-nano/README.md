# mms-hto-nano (Minica Huitoto, 105,813 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Minica Huitoto** (`hto`), distilled from `facebook/mms-tts-hto` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,184 | `445106b363f3666c42f76b0a52cd07bb8d72f9d110034f3de21b037dfda3da54` |
| `meta.json` | 1,104 | `6b77832e11a07b0147d31d3a6622696318363c6e8b2334ec8ada66cb203f37f5` |
| `nano_q8_meta.h` | 6,408 | `8e34199a7440819656cd8ebd360e029e266842fd3c82159e12f32f1f2b3f20cb` |
| `vocab.json` | 866 | `ac58a9dcc3a2416d511abb23bbda0a50c4cd14810eb2ccabd406ad178caa79f6` |

## License & Attribution

Teacher model `facebook/mms-tts-hto` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Afe izoide comecɨ fáitate raa jóoneñega comue pan izoide." --voice hto-nano`.
