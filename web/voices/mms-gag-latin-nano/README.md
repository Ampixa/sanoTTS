# mms-gag-script_latin-nano (Gagauz (Latin), 105,739 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Gagauz (Latin)** (`gag-script_latin`), distilled from `facebook/mms-tts-gag-script_latin` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,880 | `0441ec588d31fcc130b2cf30cb92b0b0ae2d3f7a98b349b220d2b77045fba768` |
| `meta.json` | 1,130 | `54bab533b3994a1e35a5770332ec8eba67a26f00f748df2de99aa51ac0cc614e` |
| `nano_q8_meta.h` | 6,407 | `be3499ca55dd556f1a8df7c77246cb945bd41dfe4e86292ae206ed570d948772` |
| `vocab.json` | 882 | `cff23df6f58bbbef970bedd7ea3db0c42a1374b109292e61b85f3fbb9a87a300` |

## License & Attribution

Teacher model `facebook/mms-tts-gag-script_latin` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Türkan Şoray taa küçüklüktän göstermiş çekilmesini kinoya." --voice gag-latin-nano`.
