# mms-cek-nano (Eastern Khumi Chin, 105,665 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Eastern Khumi Chin** (`cek`), distilled from `facebook/mms-tts-cek` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,592 | `feaaf72b924f9a7349e3c85c8e26f5fa8b24a19212ccd5d878760140bda6019f` |
| `meta.json` | 1,104 | `0a42dabb212f084493617c9bff70a4ed15dc1f0e0ea9c7f924c4d88d290cd0ee` |
| `nano_q8_meta.h` | 6,405 | `7446fd4ddcbe392ba83f17495fe0512a8d1032d8e58353e3becedaa877a40b98` |
| `vocab.json` | 834 | `003cfaa4b7f4515d68cb244038e5c06f3fa875ce1340b6a0a8db5ba095750200` |

## License & Attribution

Teacher model `facebook/mms-tts-cek` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "angmacae ih angraeng lumuek to angraeng tangkhang hmaa ah vah o moe," --voice cek-nano`.
