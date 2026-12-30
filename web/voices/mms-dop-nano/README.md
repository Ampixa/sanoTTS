# mms-dop-nano (Lukpa, 105,517 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Lukpa** (`dop`), distilled from `facebook/mms-tts-dop` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,000 | `6312b792d3b7fb9eaa0972a25ccc49720096c0134afca7f56aa9d58b2ca9fe0c` |
| `meta.json` | 1,104 | `840c5636a4e4f525db9a1b99a504b0e56e8fec11463f0af6171c115fbbc260b5` |
| `nano_q8_meta.h` | 6,405 | `5c95b30ae5791be000eeb2781ae44089561772ca2d28a27848e3507aedb8dc74` |
| `vocab.json` | 820 | `792a4cd06f6ae91c2218afe30c1258c468a9c2dffecc2dd65eee5e11201cc74a` |

## License & Attribution

Teacher model `facebook/mms-tts-dop` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "2 Ɩsɔ sɛɛlaa kpekəle nyə́ma mpa mɛ ɩ́ wɛ Kɔlɛntɩ taa tɔɣɔ tə ŋmaa-kɛ." --voice dop-nano`.
