# mms-iou-nano (Tuma-Irumu, 105,739 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Tuma-Irumu** (`iou`), distilled from `facebook/mms-tts-iou` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,880 | `f8604eff558921c3ac2443579b0e3445ef62f654f04447a3506c0f395653909e` |
| `meta.json` | 1,104 | `832a1e95e5fe9d35847edc8de08a89cb257871c05f9d2c8302a79253f8c4249a` |
| `nano_q8_meta.h` | 6,407 | `be3499ca55dd556f1a8df7c77246cb945bd41dfe4e86292ae206ed570d948772` |
| `vocab.json` | 846 | `6865f8f4a7b9047e11cb011e7aa741541947f66baa653feb7aac2ad259391f65` |

## License & Attribution

Teacher model `facebook/mms-tts-iou` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "1 Jon 11Manbiŋam, irit kehäromi nikek unitäŋo mebärini yäŋahäk täkamäŋ." --voice iou-nano`.
