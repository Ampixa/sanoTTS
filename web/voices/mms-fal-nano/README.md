# mms-fal-nano (South Fali, 105,739 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **South Fali** (`fal`), distilled from `facebook/mms-tts-fal` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,880 | `92628a264d898c487142932d3920be31297431526c90e016f4905e15387a61fe` |
| `meta.json` | 1,104 | `b08d3b742ad085e3a47bad205ebfbda5b6e11cf122ef5a3ebfe9fec40cd62808` |
| `nano_q8_meta.h` | 6,407 | `be3499ca55dd556f1a8df7c77246cb945bd41dfe4e86292ae206ed570d948772` |
| `vocab.json` | 854 | `5af3d709478bcb5c3d18cfd443068ccf1f892f5dbbba0ada14c51af15b97e3e0` |

## License & Attribution

Teacher model `facebook/mms-tts-fal` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Ngam un tâage jàk ticèngsunum tèem mum a gin Nitcoorra." --voice fal-nano`.
