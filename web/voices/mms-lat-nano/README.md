# mms-lat-nano (Latin, 105,073 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Latin** (`lat`), distilled from `facebook/mms-tts-lat` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,224 | `557650e037d5e192f7c58a6f038fe217eee334c0406db93baed862bcb2b019f1` |
| `meta.json` | 1,104 | `587f224eee9818cb44a4bef0878d3ae04f56526abb34112824a60515b9302a20` |
| `nano_q8_meta.h` | 6,401 | `659e11a1b839ab2270bb72e219bc4eb8f5c4abe91d3b8b2e79a2ac55085ff7ca` |
| `vocab.json` | 731 | `a663990d885668d513ff34aaa4ae615a3a7149713ef1e368ce4b325d5ca39b93` |

## License & Attribution

Teacher model `facebook/mms-tts-lat` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Die quodam gregi Nazarenorum nihil est quod agant." --voice lat-nano`.
