# mms-gso-nano (Southwest Gbaya, 105,591 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Southwest Gbaya** (`gso`), distilled from `facebook/mms-tts-gso` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,288 | `e333081a4c39b7e2e5acdb3a854f503af4fc84d517ca90f83565fdb9bf9be3e6` |
| `meta.json` | 1,104 | `7fc2fd18891f4bb6948c24dc8ffe7bc67af79618f78bf99232f71f81882ea7a0` |
| `nano_q8_meta.h` | 6,405 | `39a88786886263da47f6f1489af36a83c657a369f8740641ab5bb9c3cddeb2de` |
| `vocab.json` | 825 | `64bdea8cee3bb154a1f6bd9d475a0e443c597336a8126af6bdaedd6ffffcf5b8` |

## License & Attribution

Teacher model `facebook/mms-tts-gso` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Hapata a kɛatɛ nɛ mbwa, nɛ a baa wal nɛ ha kandɔnu Masedoane." --voice gso-nano`.
