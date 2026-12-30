# mms-kac-nano (Kachin, 104,851 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kachin** (`kac`), distilled from `facebook/mms-tts-kac` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,328 | `ffb7b2fb77a88374f2d5ea1be49c4fb743768a0a39a586b72eb4851872fc2cca` |
| `meta.json` | 1,104 | `a2e244f9fb1f565cc128f7aea23194c2e6ce4946328363629ac838f287e05219` |
| `nano_q8_meta.h` | 6,401 | `61551fc89c470b5e085f9861cc65010fd5fe0ca4779219f99ed15be94fce2e94` |
| `vocab.json` | 688 | `436483347275ee26c678902a5fa84624db4d6d284a2013d727f1625ad9a32315` |

## License & Attribution

Teacher model `facebook/mms-tts-kac` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Simsa lam tam ai gaw myu sha yawng myit hkrum ai lam rai kun?" --voice kac-nano`.
