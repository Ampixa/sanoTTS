# mms-cui-nano (Cuiba, 105,739 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Cuiba** (`cui`), distilled from `facebook/mms-tts-cui` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,880 | `d6d2ae34bf45b193ccda97dc202444df07060d89137b9098c7e57d0dd27d2647` |
| `meta.json` | 1,104 | `d8ed609012806392e8e1191cab4b47e0ec66077328e39fda6709656b123346cb` |
| `nano_q8_meta.h` | 6,407 | `be3499ca55dd556f1a8df7c77246cb945bd41dfe4e86292ae206ed570d948772` |
| `vocab.json` | 853 | `5f073550e944231d7289cdb52f1b06ed1940949f2567aa34fac12c51af179d72` |

## License & Attribution

Teacher model `facebook/mms-tts-cui` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "1Meje barapo diwese Jesucristo pia pamo susatopiwi tatsi yabara." --voice cui-nano`.
