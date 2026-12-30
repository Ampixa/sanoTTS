# mms-biv-nano (Southern Birifor, 105,739 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Southern Birifor** (`biv`), distilled from `facebook/mms-tts-biv` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,880 | `6c0dcbfd32b27803e82e813d0753f78229c88259cc324922ef9021d0e6ae9481` |
| `meta.json` | 1,104 | `d9a4fb94a25eb855fe0a8b9900afc0d80f13375fc69ff4e5a6b7dc6d8f3d317f` |
| `nano_q8_meta.h` | 6,407 | `be3499ca55dd556f1a8df7c77246cb945bd41dfe4e86292ae206ed570d948772` |
| `vocab.json` | 856 | `a5b1a3e10139b2001ff44cbdddfb22109538fd46d12efb069f321dd1c5d90313` |

## License & Attribution

Teacher model `facebook/mms-tts-biv` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "5 Nãaŋmɩn den nie ir sɩ ka sɩ ɩ a wʋ bibiir tu a Yesu Kɩrɩsɩto 'yɔ̃ɔ." --voice biv-nano`.
