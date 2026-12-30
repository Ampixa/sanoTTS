# mms-awa-nano (Awadhi, 108,699 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Awadhi** (`awa`), distilled from `facebook/mms-tts-awa` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 194,720 | `a92c1ebbe13bc35218fc09b073fd4e6efe26bd7b25d39307af22291de132f28e` |
| `meta.json` | 1,104 | `fef0fe16a3c58b968d126e5c04360b024ffabfdca19d55a6e79c27465ad1bd58` |
| `nano_q8_meta.h` | 6,415 | `b0c8d979bb8bca3e39e08ba7f310cccee3dfe20802d01b6864434327bdaf8106` |
| `vocab.json` | 1,492 | `5ff9caf37ea997fe45c701c8aa005f9c70527d1625b0ecfa2cf91c699e8aa1fd` |

## License & Attribution

Teacher model `facebook/mms-tts-awa` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "1उहइ दिन ईसू उ घरवा क छोड़िके झिलिया क किनारे उपदेस देइ जाइ बइठा।" --voice awa-nano`.
