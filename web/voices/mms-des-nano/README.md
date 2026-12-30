# mms-des-nano (Desano, 106,331 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Desano** (`des`), distilled from `facebook/mms-tts-des` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,248 | `b304378f80831f30c448e18b5bae88abbc0fad4695175ffc2bf1b3fed7fc5e96` |
| `meta.json` | 1,104 | `1f5316d46c24cd5af17af8a37416f70ecaa7112f7e7d8039435bb84c1b24eaf0` |
| `nano_q8_meta.h` | 6,409 | `d701dba32fbb1262204208a0459c8cb2b82a343129d8772755a6a11765b357c7` |
| `vocab.json` | 966 | `cb7f5548ff4fe608e796c901fa165453a01eef9c5305d6a0c87d5ea457b6f16b` |

## License & Attribution

Teacher model `facebook/mms-tts-des` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Yʉ eropa arĩ werecʉ̃ peenique mʉa yʉre dohpaguere." --voice des-nano`.
