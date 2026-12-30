# mms-cbs-nano (Cashinahua, 106,331 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Cashinahua** (`cbs`), distilled from `facebook/mms-tts-cbs` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,248 | `b015fe8798222ee8b4a86a50aa2e3c5a066dab558d6b6dd8625b9c09376fadf1` |
| `meta.json` | 1,104 | `656294b80fdabe9a9d3d3afcf9d73197aa83d95fe87691d9065068d1d37e26f0` |
| `nano_q8_meta.h` | 6,409 | `d701dba32fbb1262204208a0459c8cb2b82a343129d8772755a6a11765b357c7` |
| `vocab.json` | 956 | `d9534016f939f17fab3a0fb43612f6a1cedc644ff535a8b4f0a11d47de7d4a27` |

## License & Attribution

Teacher model `facebook/mms-tts-cbs` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "11 Nuitapaibu matube jiweabu man jatu duawapaketiduki." --voice cbs-nano`.
