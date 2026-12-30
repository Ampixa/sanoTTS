# mms-cac-dialect_sansebastiancoatan-nano (Chuj (San Sebastian Coatan), 106,405 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Chuj (San Sebastian Coatan)** (`cac-dialect_sansebastiancoatan`), distilled from `facebook/mms-tts-cac-dialect_sansebastiancoatan` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,552 | `279e3976e880524e2a3af5a18f38e4b0ae1509a84d4d5fbbab837823c7fbef29` |
| `meta.json` | 1,158 | `0d51a91d9dbffbddfaba008ee627406da8064a235b76b8956f12b3b851af48a4` |
| `nano_q8_meta.h` | 6,409 | `54d61ef714537d9697b7b8dac140a6f6c1dccfab4c86d165a201cc973dd6a015` |
| `vocab.json` | 1,023 | `6a2fa4376e2b298e758519db705ab9a56af3b5cf2f88a7d4e3900fdd3ab6906f` |

## License & Attribution

Teacher model `facebook/mms-tts-cac-dialect_sansebastiancoatan` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "13 Yujto a Dios Syal Yuj Smasanil, max scha yab' comon lolonel syal eb'." --voice cac-sansebastiancoatan-nano`.
