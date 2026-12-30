# mms-gil-nano (Gilbertese, 104,925 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Gilbertese** (`gil`), distilled from `facebook/mms-tts-gil` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,632 | `5833483d4021fb6e7c1fa232611f1eb69ca02d01de4b197327c0654ae009c9e4` |
| `meta.json` | 1,104 | `4f2b529af9195625555152508dc2219af1ed309f3f9182f2454ad19fc68fe379` |
| `nano_q8_meta.h` | 6,401 | `537a8399f8846ea8155f2c0f9f485efb7cf0d12e5e1587075c57b2228b1a5563` |
| `vocab.json` | 701 | `aaf9a92b773adb05118fb609efc5e75df7c28b34cc8de55429398f7fa0cc6b95` |

## License & Attribution

Teacher model `facebook/mms-tts-gil` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "21 Bwa maiuu bon ibukini Kristo, ao mateu boni kakabwaiau." --voice gil-nano`.
