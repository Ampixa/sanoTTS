# mms-ati-nano (Attié, 105,221 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Attié** (`ati`), distilled from `facebook/mms-tts-ati` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,816 | `5a3b3eea9496bb83ec21045d1371748373f46048e5914f2da20ee14cbda6fcd9` |
| `meta.json` | 1,104 | `b73a94b4eed6de2e74ad4f8f3d00356600021017069e81ef9014a6c3fa8761df` |
| `nano_q8_meta.h` | 6,404 | `fb534e58df766277870e45c51aec76ff14c14e43db3755a27215f19d6f80e947` |
| `vocab.json` | 757 | `081593d8b878ea0596e375de829e0304a8cb658ec313c3f597c4161f2f9a9ffa` |

## License & Attribution

Teacher model `facebook/mms-tts-ati` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Watchtower Bible and Tract Society of New York, Inc." --voice ati-nano`.
