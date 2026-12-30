# mms-alp-nano (Alune, 105,147 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Alune** (`alp`), distilled from `facebook/mms-tts-alp` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `2f2b9a327666ea0d5f9091b8a226bc9a167e1c775616065eecffc8fcdfc0b734` |
| `meta.json` | 1,104 | `72a91874dfe31e21df087436a5efc172d381f5fee649caf9eb6ad4ca83a1243c` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 740 | `0a872229d957a688b194cab982db3dfa475b15645028b89714484eb3b623279f` |

## License & Attribution

Teacher model `facebook/mms-tts-alp` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Au hlaleke loko Kristuse Yesuse rame roma meije peneka." --voice alp-nano`.
