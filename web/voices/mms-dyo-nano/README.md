# mms-dyo-nano (Jola-Fonyi, 105,443 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Jola-Fonyi** (`dyo`), distilled from `facebook/mms-tts-dyo` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,696 | `e34eb8a3a099f39739b5ce53f56cc649bfebe0970f4e28c6ce2a64b223cce7dc` |
| `meta.json` | 1,104 | `7da08e024b7684473433516da67d50177c2a17f47b1f2a0e38d5de955e4a373e` |
| `nano_q8_meta.h` | 6,405 | `2a1e17776e480cef528d7eab1cc30ddab894dcb2ab1df3b041b64a4fa4a328e7` |
| `vocab.json` | 801 | `a6c00a1cb5b12d077f4f7ea5ad1f3540428bf42248d858599eedf74e33ba758e` |

## License & Attribution

Teacher model `facebook/mms-tts-dyo` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Nan áriiŋubomi, di kújeetumoomi bee di kalimbisak kammi di fatiyenaay." --voice dyo-nano`.
