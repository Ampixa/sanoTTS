# mms-cwt-nano (Kuwaataay, 105,369 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Kuwaataay** (`cwt`), distilled from `facebook/mms-tts-cwt` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,408 | `cd792a156e9877aef5084210e8528393668dca340a49181a70f9203dad60f5af` |
| `meta.json` | 1,104 | `24f5d1c6bdad91f171c52b8699134482c43c19387fdb879e552e6ec16b2f3d78` |
| `nano_q8_meta.h` | 6,405 | `83f061f1df48ea6fbca9d7b513eab3f888f52b9ea927f4dc599852d06ba1cf8d` |
| `vocab.json` | 787 | `eb7e76e6e6450505ab6a11d8821d28cc9661e4950ce2b853d31463e864143350` |

## License & Attribution

Teacher model `facebook/mms-tts-cwt` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Náami ésunduk ehaŋa énuutin te mo iŋi hásufa hu, abe n'elajo t'emoŋio." --voice cwt-nano`.
