# mms-boj-nano (Anjam, 105,739 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Anjam** (`boj`), distilled from `facebook/mms-tts-boj` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,880 | `c2efe49e2f49c9c16b40f83f9a0a4407e0b1ded317bc837c7d4e8f6af3abf11f` |
| `meta.json` | 1,104 | `76bc872c3bbcfefd2f6418bc9635ce23414e30792981ea6b811b80baadfcd667` |
| `nano_q8_meta.h` | 6,407 | `be3499ca55dd556f1a8df7c77246cb945bd41dfe4e86292ae206ed570d948772` |
| `vocab.json` | 846 | `048b61143cd52d2a273e9edf15e68c2e98221d06d5ccb87976045c47b1bc205c` |

## License & Attribution

Teacher model `facebook/mms-tts-boj` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "1Endi Yesus Kristus aqa moma naŋgo ñam kalil." --voice boj-nano`.
