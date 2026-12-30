# mms-cwe-nano (Kwere, 105,221 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kwere** (`cwe`), distilled from `facebook/mms-tts-cwe` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,816 | `8df24523edf42cc580b9b0f021fc47499fe9b744795308a0b9f9a534826ced6d` |
| `meta.json` | 1,104 | `33bd5157d68111d80ee0ffa49f623b928196c5b53f28d77bb2f9780c78bc21fd` |
| `nano_q8_meta.h` | 6,404 | `fb534e58df766277870e45c51aec76ff14c14e43db3755a27215f19d6f80e947` |
| `vocab.json` | 753 | `478008dddf51a91f61b211a141634929d0242e01888d7329ab316cff55ae928d` |

## License & Attribution

Teacher model `facebook/mms-tts-cwe` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Weka makombelo yawo haulongozi ha ichigoda cha chifalume na walonga," --voice cwe-nano`.
