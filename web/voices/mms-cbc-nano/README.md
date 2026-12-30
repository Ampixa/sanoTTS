# mms-cbc-nano (Carapana, 106,109 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Carapana** (`cbc`), distilled from `facebook/mms-tts-cbc` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,368 | `9c30a262aa926980e283f004a90a5a7f5c80b4ec18f863bae7e94de7d9dc98b7` |
| `meta.json` | 1,104 | `96f14eaff366505cbbec17435ee072390011e0232d8206c1df4a943e79b93fcb` |
| `nano_q8_meta.h` | 6,409 | `6c4c414d35d7dab78a0c6d8dca53a302420bddfe0f2380b48cb3d9382cc4fe7e` |
| `vocab.json` | 924 | `28160cdf7307d50f73b13dbce83ebcc238bf86d7ef2a39379a080ade75f6d1b6` |

## License & Attribution

Teacher model `facebook/mms-tts-cbc` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ti yeri pũna pu̶ame marĩ mena nicõã ninucũgaro tocãnacã rũ̶mu̶a." --voice cbc-nano`.
