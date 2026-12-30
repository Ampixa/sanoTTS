# mms-bgc-nano (Haryanvi, 107,589 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Haryanvi** (`bgc`), distilled from `facebook/mms-tts-bgc` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 190,288 | `a550ae5c8eec7ec61d6b61a65f212576e896210febab3126de16fb8541442490` |
| `meta.json` | 1,104 | `d8a53e2616816622a136887b9924fd5a21d1cfb27c34428293628bb25add185a` |
| `nano_q8_meta.h` | 6,412 | `d12968cff928fb060501aae197cb129e66bd57ac74a6fd4546ffa4a6024bf31f` |
| `vocab.json` | 1,287 | `fa6cfe5f2fd5ca22ae5436eeb37dbfdf98710e458163b293ea7d70e248638f63` |

## License & Attribution

Teacher model `facebook/mms-tts-bgc` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "वो राजा दाऊद का वंशज था, अर राजा दाऊद अब्राहम का वंशज था।" --voice bgc-nano`.
