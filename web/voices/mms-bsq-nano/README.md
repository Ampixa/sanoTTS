# mms-bsq-nano (Bassa, 107,367 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Bassa** (`bsq`), distilled from `facebook/mms-tts-bsq` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 189,392 | `85448df520ad8fb816140c5241c5370d124b65fd92a2bd1f7e6790b3f68169c2` |
| `meta.json` | 1,104 | `19b54e5140b1c971f6cb0aef38af6540dbd845aca8db73352c0fb08243b7f100` |
| `nano_q8_meta.h` | 6,410 | `69aa2ab12981355d3028a6475935d955862113e8a002a756f2fd11f43dac9c45` |
| `vocab.json` | 1,165 | `6117744bdcbc434539ece4a58fc45081566463b28ba9e1a9b1d379051400a02d` |

## License & Attribution

Teacher model `facebook/mms-tts-bsq` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Sepóɛɖé wa nì ɖé à dyí-poìn-poìn vɛ̀nɛ̀ ɓěɔ̀ ɖò mú muɛń jè." --voice bsq-nano`.
