# mms-ipi-nano (Ipili, 104,703 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Ipili** (`ipi`), distilled from `facebook/mms-tts-ipi` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 178,736 | `800d6e1687b8547200787adbf5a406a34f7ac504730dc49d7bc6dc9d56635bfe` |
| `meta.json` | 1,104 | `accfd27657ca76cd3df064988b79110132bcd4d3c78369d8399988d13ca6ac6b` |
| `nano_q8_meta.h` | 6,401 | `a0ad799753a42a4e57265a74bb11e4b81a42cfa38074cc2823693e5d29447c00` |
| `vocab.json` | 663 | `f805a7c976c4dc19f4a9c295cf67dfa352a4949cce6404a08f490562cb9d9737` |

## License & Attribution

Teacher model `facebook/mms-tts-ipi` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Tene okonena, nambato yame waka wandakali yakama pii mindi langeyo." --voice ipi-nano`.
