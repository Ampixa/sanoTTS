# mms-dzo-nano (Dzongkha, 107,219 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Dzongkha** (`dzo`), distilled from `facebook/mms-tts-dzo` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 188,800 | `b01fcf418f2eca9bafbd479013cf66e6ab6bf9d5e35e50177c51106d507f4cfc` |
| `meta.json` | 1,104 | `97a2b92efee7860c8d1225cedbf117f3d46762d0982dedb04bd100008120cb7d` |
| `nano_q8_meta.h` | 6,409 | `d69f8cbc3129b2b0ed72de59df95f25ed8f30cb3d2f63e7ee75791c6e1225903` |
| `vocab.json` | 1,218 | `a2106dd226fa51052cb23fe4477cafe1829421decc339c5f4356282f2ae77f67` |

## License & Attribution

Teacher model `facebook/mms-tts-dzo` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "ཧོང་ཀོང་ནང་མང་གཙོའི་བསྒྱུར་བཅོས་བཀག་འགོག་བྱས་མེད་ཅེས་བརྗོད་པ།" --voice dzo-nano`.
