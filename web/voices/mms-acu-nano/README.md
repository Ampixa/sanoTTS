# mms-acu-nano (Achuar-Shiwiar, 105,517 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Achuar-Shiwiar** (`acu`), distilled from `facebook/mms-tts-acu` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,000 | `8fdf5f54cbfb3e4f78f998cced692bb6feece0b341267a3b61be088f626a45b1` |
| `meta.json` | 1,104 | `bcda703f613f123bee4bf75f64c183315b40f6d076824dd88fd9253a27021d69` |
| `nano_q8_meta.h` | 6,405 | `5c95b30ae5791be000eeb2781ae44089561772ca2d28a27848e3507aedb8dc74` |
| `vocab.json` | 813 | `41b8eb4c041563b8a0fe8ff3b03b906ec40369a30a6f08513147d75bee1d6319` |

## License & Attribution

Teacher model `facebook/mms-tts-acu` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Nu aarmauka aints ainau mash ausarti tusar ju papinum aarmawaitai." --voice acu-nano`.
