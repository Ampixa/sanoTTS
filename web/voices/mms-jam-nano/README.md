# mms-jam-nano (Jamaican Patois, 105,073 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Jamaican Patois** (`jam`), distilled from `facebook/mms-tts-jam` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,224 | `203953089eecad723a45e4c72e9f4d3883b6b098d1d02a4e8bd4b036ce2c3dde` |
| `meta.json` | 1,104 | `5fb5768259016bf729a32d1ebf941a0b76e8cd9b37b12d7fc6ba4a4aab06805a` |
| `nano_q8_meta.h` | 6,401 | `659e11a1b839ab2270bb72e219bc4eb8f5c4abe91d3b8b2e79a2ac55085ff7ca` |
| `vocab.json` | 729 | `bf82692c87ffb55b871e49384826dfdb9aac5204dfea6993ab2559116e42cc3d` |

## License & Attribution

Teacher model `facebook/mms-tts-jam` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Its a wonderful translation, and the story behind it is fascinating." --voice jam-nano`.
