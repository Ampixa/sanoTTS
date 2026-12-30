# mms-cni-nano (Asháninka, 105,221 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Asháninka** (`cni`), distilled from `facebook/mms-tts-cni` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,816 | `1c9cb336b38fdb8d27a644fbe1193c64941322c7e06e71e0a8bd6778eb70c253` |
| `meta.json` | 1,104 | `38ed636af20d8c67bd91cdf5219246427b78a29433837339588c885577733573` |
| `nano_q8_meta.h` | 6,404 | `fb534e58df766277870e45c51aec76ff14c14e43db3755a27215f19d6f80e947` |
| `vocab.json` | 753 | `9383f4346c5ee1ac952df56978ec9136ce156e386fa59e5ed37c53cb15749b6c` |

## License & Attribution

Teacher model `facebook/mms-tts-cni` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Oneapaatiiro jocanaja mapi yashitacotanteevetacariri." --voice cni-nano`.
