# mms-cbt-nano (Chayahuita, 105,073 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Chayahuita** (`cbt`), distilled from `facebook/mms-tts-cbt` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,224 | `4bb87f0e8a62b839bd09462a575cd88b0c4ad16e5e58660ffee51139859e4e8b` |
| `meta.json` | 1,104 | `64b05edf0506c57c6e24bbc5bde759b05faf41ee713c18b504d6258a5ea8ecce` |
| `nano_q8_meta.h` | 6,401 | `659e11a1b839ab2270bb72e219bc4eb8f5c4abe91d3b8b2e79a2ac55085ff7ca` |
| `vocab.json` | 736 | `dd32b3b9dfd2f68333472b83b1e166765b9056bcf92631b2c2836ffeae14e825` |

## License & Attribution

Teacher model `facebook/mms-tts-cbt` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Cancanëma quëran Yosë anitotarinquëma huachi." --voice cbt-nano`.
