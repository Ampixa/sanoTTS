# mms-cas-nano (Tsimané, 107,293 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Tsimané** (`cas`), distilled from `facebook/mms-tts-cas` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 189,104 | `b7c49f96749479f78dcffcd074ad69a0ebf631baf23e9bf54198ec965b77cb30` |
| `meta.json` | 1,104 | `0675db008c82af33e9a0261f5f0e7109151d4c4e12e5e82a8180165a255407a4` |
| `nano_q8_meta.h` | 6,409 | `3969fea27a94d760882e092f7b94c61d813106b85bf8a1f8e8805ddcf5e05188` |
| `vocab.json` | 1,144 | `4de0d01aaaa13cc68ed269e93eb2eb7d7a5dbe312b9c1d8e3a89e13ea3b53e29` |

## License & Attribution

Teacher model `facebook/mms-tts-cas` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Chime'dye yụ jam jeñejtyity uts tsim'tety querec̣ha." --voice cas-nano`.
