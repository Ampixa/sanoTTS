# mms-cso-nano (Sochiapam Chinantec, 105,813 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Sochiapam Chinantec** (`cso`), distilled from `facebook/mms-tts-cso` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 183,184 | `70f3a73129c3b28236aa782443beaf0062d3aa054bef8d33aca5249ca4e9c48d` |
| `meta.json` | 1,104 | `adefa6534d709dced6307c74c98ece09c820d1506e3cf3ac32d217064004243b` |
| `nano_q8_meta.h` | 6,408 | `8e34199a7440819656cd8ebd360e029e266842fd3c82159e12f32f1f2b3f20cb` |
| `vocab.json` | 866 | `1e0bbe20994b748110a776aea1735e5f55dfedab9049a807aa0470d83210bdaa` |

## License & Attribution

Teacher model `facebook/mms-tts-cso` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "LOS HECHOS DE LOS APÓSTOLES 3" --voice cso-nano`.
