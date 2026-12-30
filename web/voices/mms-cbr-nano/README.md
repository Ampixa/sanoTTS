# mms-cbr-nano (Cashibo-Cacataibo, 105,739 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Cashibo-Cacataibo** (`cbr`), distilled from `facebook/mms-tts-cbr` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,880 | `149382f7ae7e2e19d66d8c4a36e51a480e9d3303540db81e886b73071e4ceffd` |
| `meta.json` | 1,104 | `43a7f8e3f49dbfedaedbf0a601959ada50ec165aad3aee60b906322819fa2752` |
| `nano_q8_meta.h` | 6,407 | `be3499ca55dd556f1a8df7c77246cb945bd41dfe4e86292ae206ed570d948772` |
| `vocab.json` | 855 | `4054709df8ab1546bc0da28de4a5e60dce34e28a4b9f89bd787662c3745f1e2d` |

## License & Attribution

Teacher model `facebook/mms-tts-cbr` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "A ÑUCAMA SINANXUN CA AXA ANU TIMËCË UNICAMAN ËSAQUIN CAXA:" --voice cbr-nano`.
