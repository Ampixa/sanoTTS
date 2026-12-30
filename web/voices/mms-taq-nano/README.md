# mms-taq-nano (Tamasheq, 105,739 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Tamasheq** (`taq`), distilled from `facebook/mms-tts-taq` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,880 | `0f6ed7a956c57409743bb9f9237e0ba7c08a139047ffecfd5f8d3de662b2c888` |
| `meta.json` | 1,104 | `f4db32c78758809c33b140f260f9bb531d05eb183f3ee8a4ecade1a1071a26a9` |
| `nano_q8_meta.h` | 6,407 | `be3499ca55dd556f1a8df7c77246cb945bd41dfe4e86292ae206ed570d948772` |
| `vocab.json` | 858 | `600432c7e894e59ff694fd8ad0bceba9e55faeb9f083529781bc3500cd25ee43` |

## License & Attribution

Teacher model `facebook/mms-tts-taq` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "ⵍⵍⴰ ⵉⴳⴳⴰⵔ ⵜⵉⴼⴰⵡⵜ ⵅⴼ ⵜⵎⵥⵕⴰ ⴷ ⵉⵎⵏⴰⴷⵏ ⵏⵏⴰ ⵓⵔ ⵉⵙⵙⵉⵏ ⵢⴰⵏ, ⴰⵎ ⵓⵙⵓⴷⵙ ⴰⵏⴰⵎⵓⵏ ⴰⵇⴱⵓⵔ ⵏ ⴰⵢⵜ ⵃⴷⵉⴷⴷⵓ ⴷ ⵓⵣⵔⴼ" --voice taq-nano`.
