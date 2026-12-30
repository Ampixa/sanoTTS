# mms-cce-nano (Chopi, 105,221 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Chopi** (`cce`), distilled from `facebook/mms-tts-cce` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,816 | `d3492b57b4dc2f29926f54069ed8f1358eb96faaaec093a43418272bfeda80a5` |
| `meta.json` | 1,104 | `85edb6d741cd57ee38ce39f1c4c2b448c4a47c07a73a20a3bc935cf2ffb27a70` |
| `nano_q8_meta.h` | 6,404 | `fb534e58df766277870e45c51aec76ff14c14e43db3755a27215f19d6f80e947` |
| `vocab.json` | 755 | `74efbe548138a0130b3a5477e3a05f5b1be091c553ee8507606d6a78733c8da6` |

## License & Attribution

Teacher model `facebook/mms-tts-cce` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Mhaka ya hombe ngu kuhunduluka hi maha txivangwa txa txiphya." --voice cce-nano`.
