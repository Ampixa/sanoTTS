# mms-heh-nano (Hehe, 104,925 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Hehe** (`heh`), distilled from `facebook/mms-tts-heh` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,632 | `244d5406e5609de2131b74f52d6896030bc446c4c5f963645f7804cbe1365ec7` |
| `meta.json` | 1,104 | `9a868fff5d1770d6731b6206510fe2c295c3f9de5b2f62c91b402ad6327c88da` |
| `nano_q8_meta.h` | 6,401 | `537a8399f8846ea8155f2c0f9f485efb7cf0d12e5e1587075c57b2228b1a5563` |
| `vocab.json` | 701 | `646dbb4203776a81d651640a45e5d09435a3ea26b49352173932d83f6ad143b8` |

## License & Attribution

Teacher model `facebook/mms-tts-heh` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "2 Yesu na avanyigendo vakwe vave vikong'ana valye ikilyo cha pamihye." --voice heh-nano`.
