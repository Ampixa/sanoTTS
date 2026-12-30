# mms-apb-nano (Sa'a, 105,739 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Sa'a** (`apb`), distilled from `facebook/mms-tts-apb` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,880 | `d098747a8fe245bf02bca14bf8cec533ce82d52b5de9aba3ffa4fe5a27f64a0a` |
| `meta.json` | 1,104 | `f59298b6c600861ef1523ba09e8cd2d2e8bef44c0841ba39fb3f5534b442594b` |
| `nano_q8_meta.h` | 6,407 | `be3499ca55dd556f1a8df7c77246cb945bd41dfe4e86292ae206ed570d948772` |
| `vocab.json` | 848 | `23b8d8d2fba66c85aaced732aba81dd06addbef78a05f8adab2f65e49ef3f33a` |

## License & Attribution

Teacher model `facebook/mms-tts-apb` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Tataroha Diana I Sulie A Jisas Kraes Nge A" --voice apb-nano`.
