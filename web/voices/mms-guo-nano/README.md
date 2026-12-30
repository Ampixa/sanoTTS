# mms-guo-nano (Guayabero, 105,739 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Guayabero** (`guo`), distilled from `facebook/mms-tts-guo` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,880 | `75d1935bf39d90dd237745afc92b77e6ed42befadf3909165a18bec549c8bd30` |
| `meta.json` | 1,104 | `c77336c942cdb9140683ddf8f9dea5fbe24abbd0b4f362ae368fe73bf449a7ad` |
| `nano_q8_meta.h` | 6,407 | `be3499ca55dd556f1a8df7c77246cb945bd41dfe4e86292ae206ed570d948772` |
| `vocab.json` | 853 | `00b54b5c0638e32f26b1166695f255511bc2092b983d11ccfc75ed9b97295266` |

## License & Attribution

Teacher model `facebook/mms-tts-guo` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Japon nalaelsaxael Espíritu Santo pejpamamaxtat." --voice guo-nano`.
