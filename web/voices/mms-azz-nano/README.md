# mms-azz-nano (Highland Puebla Nahuatl, 105,369 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Highland Puebla Nahuatl** (`azz`), distilled from `facebook/mms-tts-azz` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,408 | `4450a9f33778113994a3f4d3348fa47591279cd7fa1da061cc7e6315e5bf33cb` |
| `meta.json` | 1,104 | `1c406b0c83de1693f02ea476945851b453fcd9e006d57f9c25419f6a14b7b6ab` |
| `nano_q8_meta.h` | 6,405 | `83f061f1df48ea6fbca9d7b513eab3f888f52b9ea927f4dc599852d06ba1cf8d` |
| `vocab.json` | 785 | `9727ec6b2305478edb223f15cd43f159c3451737735301b8febd246ed1a12d4c` |

## License & Attribution

Teacher model `facebook/mms-tts-azz` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Huan Jesucristo catca teconeu de rey David, huan no teconeu den Abraham." --voice azz-nano`.
