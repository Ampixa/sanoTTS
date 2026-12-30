# mms-cak-dialect_santodomingoxenacoj-nano (Kaqchikel (Santo Domingo Xenacoj), 106,331 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kaqchikel (Santo Domingo Xenacoj)** (`cak-dialect_santodomingoxenacoj`), distilled from `facebook/mms-tts-cak-dialect_santodomingoxenacoj` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,248 | `25dc9abfae7772b6b1f80ac71d941b741da984b6d3d523de69b8df563c75a407` |
| `meta.json` | 1,160 | `7ddfb70c0568cf490fa5dcd07241c96e506973a5caab30a5e71afd75cffe4867` |
| `nano_q8_meta.h` | 6,409 | `d701dba32fbb1262204208a0459c8cb2b82a343129d8772755a6a11765b357c7` |
| `vocab.json` | 1,012 | `b40c1345b7b1eedd75b29e49bf625c12dc515c38c70e27f2df7c9f913f1cfc94` |

## License & Attribution

Teacher model `facebook/mms-tts-cak-dialect_santodomingoxenacoj` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ri ka-cuerpo can richin ri Ajaf Dios y jaja' can richin ri ka-cuerpo." --voice cak-santodomingoxenacoj-nano`.
