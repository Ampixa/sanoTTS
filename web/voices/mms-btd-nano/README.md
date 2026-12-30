# mms-btd-nano (Batak Dairi, 105,739 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Batak Dairi** (`btd`), distilled from `facebook/mms-tts-btd` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,880 | `48f54539a5d8c85182fbfaf534999279f94c7339f6e928f49d5008ab0f822692` |
| `meta.json` | 1,104 | `bbbb86229135951695a49a757db6e25b45c8bef3c48c0bc41006e0c76ead8fab` |
| `nano_q8_meta.h` | 6,407 | `be3499ca55dd556f1a8df7c77246cb945bd41dfe4e86292ae206ed570d948772` |
| `vocab.json` | 847 | `969839461fdbb4141439558f795b6026a398c030804214b40e6ba1c9e851b33e` |

## License & Attribution

Teacher model `facebook/mms-tts-btd` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "23 Ruah kènè mo kalak si nibagasen api lako paluahken kalak i." --voice btd-nano`.
