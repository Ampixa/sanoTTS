# mms-aeu-nano (Akeu, 104,777 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Akeu** (`aeu`), distilled from `facebook/mms-tts-aeu` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,040 | `dc06caf963c405e872526cde40f117987750926c1b4d9a3fa65500386e89c69b` |
| `meta.json` | 1,104 | `575798ff38eaa5eca52bd815ee8ebd5e15bf3dad340a5dae4c3fdd87f5141339` |
| `nano_q8_meta.h` | 6,401 | `95c6071ca2df3de60c20bf0273e9a872913bba7689f5f6e9c5d30fbce1f2729e` |
| `vocab.json` | 675 | `3488e42fd6a32314cb65c57561e026b2d76d80d16e2bf207c4915a55dd9fcceb` |

## License & Attribution

Teacher model `facebook/mms-tts-aeu` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Yaqkov nail yaq neq, Yuldav khi mail aivq nail mailnail juq ngaol." --voice aeu-nano`.
