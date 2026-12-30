# mms-gde-nano (Gude, 105,739 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Gude** (`gde`), distilled from `facebook/mms-tts-gde` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,880 | `5f60f96ff15f7c7a6c4ba058141882ab196bddb5e2877ffa46e675423f244f1d` |
| `meta.json` | 1,104 | `585619a9bc9922a74d34dd1a9f06fecba4f9a21412f7603dea732b51dc3a8eab` |
| `nano_q8_meta.h` | 6,407 | `be3499ca55dd556f1a8df7c77246cb945bd41dfe4e86292ae206ed570d948772` |
| `vocab.json` | 848 | `b940ed585b23237bb4afcf87ba8681583bc21b08a42bbb4936ab0eed1d3b602a` |

## License & Attribution

Teacher model `facebook/mms-tts-gde` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ha'ə makə ətsə əsə kadə nə majirakinə ŋga ənji dzəgunənə a shigi ahadoonə." --voice gde-nano`.
