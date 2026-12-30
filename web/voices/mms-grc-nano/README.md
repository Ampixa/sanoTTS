# mms-grc-nano (Ancient Greek (to 1453), 111,733 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Ancient Greek (to 1453)** (`grc`), distilled from `facebook/mms-tts-grc` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 206,864 | `640eca5f7b3f367d619eea6cd1ddc9ef3ec6a5e458b0515f65987d6928260fd6` |
| `meta.json` | 1,105 | `5000dd40d88c59aa6181376094aaeb89b87b8b890178b43a9bd8b1c33d4bdc06` |
| `nano_q8_meta.h` | 6,424 | `114dd18404a2982f9cf99cb52e3b04143be3e7ed9eb5c7d44b42d32d230f869c` |
| `vocab.json` | 2,115 | `ab32ea6a5a77e3e79c52ca8fb7b98c354f143ec49c61d17cdee7e624e675ce53` |

## License & Attribution

Teacher model `facebook/mms-tts-grc` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "27 εἰς δὲ τὴν γῆν ἣν αὐτοὶ εὔχονται ταῖς ψυχαῖς αὐτῶν οὐ μὴ ἀποστρέψωσιν" --voice grc-nano`.
