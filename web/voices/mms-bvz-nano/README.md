# mms-bvz-nano (Bauzi, 104,925 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Bauzi** (`bvz`), distilled from `facebook/mms-tts-bvz` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,632 | `7e68632c85f3147ec1748466d49e578d63db8a7cc6f20ecb8597cece316ada84` |
| `meta.json` | 1,104 | `f412016cab23ba218cb669d53de7817e3a25379dd4934a9f46b37a27354c58f6` |
| `nano_q8_meta.h` | 6,401 | `537a8399f8846ea8155f2c0f9f485efb7cf0d12e5e1587075c57b2228b1a5563` |
| `vocab.json` | 702 | `1cc40323cc64869d09107e33fabaff2e69a92b8a9051ff0fde1bcfbc07922232` |

## License & Attribution

Teacher model `facebook/mms-tts-bvz` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Lo, oho etei Eba lab gagoho bak lam ohomo imbo bak ab gagoham bak." --voice bvz-nano`.
