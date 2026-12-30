# mms-hui-nano (Huli, 104,925 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Huli** (`hui`), distilled from `facebook/mms-tts-hui` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,632 | `e2291ccd245c5f9219ece5a97d54e1998f16e7cd709aa88bf1d34edeadef7f2a` |
| `meta.json` | 1,104 | `0a663fc54a668ecf65473da962584a09567893d632ec175d1bf5430816bcb5dc` |
| `nano_q8_meta.h` | 6,401 | `537a8399f8846ea8155f2c0f9f485efb7cf0d12e5e1587075c57b2228b1a5563` |
| `vocab.json` | 706 | `6edcf093b6fa96aad77b05059e0f097483e801a0c0bdf510e4017e748a695e9a` |

## License & Attribution

Teacher model `facebook/mms-tts-hui` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "1 I̱ Pida Yasu Kerisonaga kogoni howa bi ogoni gilibu wia haro." --voice hui-nano`.
