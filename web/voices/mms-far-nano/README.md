# mms-far-nano (Fataleka, 104,925 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Fataleka** (`far`), distilled from `facebook/mms-tts-far` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,632 | `569ac997460ff4f96dc9ad37a4282cd3db3247f8a36318e5f5954669d39b041a` |
| `meta.json` | 1,104 | `67fb4e1f06955c0cb48032ec663c9da5d2fae0b42e640f0a21a833346e3bda3e` |
| `nano_q8_meta.h` | 6,401 | `537a8399f8846ea8155f2c0f9f485efb7cf0d12e5e1587075c57b2228b1a5563` |
| `vocab.json` | 701 | `99a45fa282c5e5436f957afa7c542bb823bb89696e4fd649bef6c741b709f3f2` |

## License & Attribution

Teacher model `facebook/mms-tts-far` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "I ta'ena na lofaa 'i Esia ta te bali ana kula kera saea ana 'i Turkey." --voice far-nano`.
