# mms-irk-nano (Iraqw, 105,369 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Iraqw** (`irk`), distilled from `facebook/mms-tts-irk` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,408 | `f70270f159970885ede4d44699568603b24c35f89e347324d4e675013bc22cb2` |
| `meta.json` | 1,104 | `0aaafa84ee1e7f1c5f00ce0fd98a3849e6cbfdb5fdbe0305ae366f5b978bb34a` |
| `nano_q8_meta.h` | 6,405 | `83f061f1df48ea6fbca9d7b513eab3f888f52b9ea927f4dc599852d06ba1cf8d` |
| `vocab.json` | 784 | `b8c18ad4f8b2874d3508c7a47f99f5da7f797e2ebf0bc1ba82637ec932c06169` |

## License & Attribution

Teacher model `facebook/mms-tts-irk` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "I baraá dákw doó /iyáy oo kudá' aa iwiit gawaá kitangwduú aleesleemu." --voice irk-nano`.
