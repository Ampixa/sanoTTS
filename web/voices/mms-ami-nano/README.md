# mms-ami-nano (Amis, 104,851 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Amis** (`ami`), distilled from `facebook/mms-tts-ami` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,328 | `886e1751b51c7d46c91c0e4d7ce6dee1d563403f4228fa083d9e1313029a7a4d` |
| `meta.json` | 1,104 | `8639866d330ac8724cdd87c364c4ac52c2bebb843cd372e59222bd6cf6991eb1` |
| `nano_q8_meta.h` | 6,401 | `61551fc89c470b5e085f9861cc65010fd5fe0ca4779219f99ed15be94fce2e94` |
| `vocab.json` | 688 | `3c1eddf920a30226fbef262f6a9124f6e17eb626f659a72e8de9a4d80dc5c625` |

## License & Attribution

Teacher model `facebook/mms-tts-ami` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "O pisatapagho nagra konini a midmak to dadmaken nagra." --voice ami-nano`.
