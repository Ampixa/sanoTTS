# mms-gub-nano (Guajajára, 105,295 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Guajajára** (`gub`), distilled from `facebook/mms-tts-gub` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,104 | `899a2badc1a30461dc047b666d703c91ace3aa90dd61be1829c1de9ac4566ac3` |
| `meta.json` | 1,104 | `afc3205a1676e27d757723d49383570d08124f41fa6afd3f38d03f9935943d60` |
| `nano_q8_meta.h` | 6,405 | `22b7beefba1522be7e7ac6e053ef7a2d0db4fb73dd1b11395424d9750f137da9` |
| `vocab.json` | 767 | `6d749f7406bccbedabd82eeda81c6490183f49cc0d687c75e184beae445b4b2b` |

## License & Attribution

Teacher model `facebook/mms-tts-gub` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "1Ywy iapo 'ym mehe we Zaneruwihawete wiko a'e." --voice gub-nano`.
