# mms-alt-nano (Southern Altai, 106,331 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Southern Altai** (`alt`), distilled from `facebook/mms-tts-alt` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,248 | `44d7f3cccc51600507d5e5324f0acb9a4bf2cedcd387d207e1abcd50a1fac774` |
| `meta.json` | 1,104 | `daad8eb990c6244d6feb8c958540cb31eae737cdad66b90ac401d1495d4fafec` |
| `nano_q8_meta.h` | 6,409 | `d701dba32fbb1262204208a0459c8cb2b82a343129d8772755a6a11765b357c7` |
| `vocab.json` | 985 | `d78f1235062ef568fcf272d67b83220d459fb7abda1676bc1a0fcbebe4ea0966` |

## License & Attribution

Teacher model `facebook/mms-tts-alt` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Кемди де тууразынаҥ олјолоорго, тударга эмезе сӱрерге јарабас." --voice alt-nano`.
