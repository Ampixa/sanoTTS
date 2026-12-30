# mms-gof-script_latin-nano (Gofa (Latin), 105,073 front params + shared universal DSP vocoder)

Zero-eSpeak tiny neural voice for **Gofa (Latin)** (`gof-script_latin`), distilled from `facebook/mms-tts-gof-script_latin` (`CC-BY-NC-4.0`, non-commercial). Pairs a ~180 KB int8 duration+acoustic front end with the shared `761 KB` `universal-mms-s128` float16 harmonic-plus-noise DSP vocoder (`24 kHz` streaming).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,224 | `504106fe15cf6767f9697ae5020814d66e499618575c46b0df8938d51f2f57cc` |
| `meta.json` | 1,130 | `d86cee50221f964319eeb32b7c316774a427fd88ca0f48447aeef0891cac9f63` |
| `nano_q8_meta.h` | 6,401 | `659e11a1b839ab2270bb72e219bc4eb8f5c4abe91d3b8b2e79a2ac55085ff7ca` |
| `vocab.json` | 753 | `bb7b3e758849d235ce39aafab22f07bab30b920ba3e2bb3fe2b303ce2c707b08` |

## License & Attribution

Teacher model `facebook/mms-tts-gof-script_latin` is licensed under **CC-BY-NC-4.0** (non-commercial). This distilled voice inherits the **CC-BY-NC-4.0** non-commercial restriction.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Install with `pip install sanotts` and run `sanotts say "Higgey issi asi paxa de7iya wode ubban iya haarees." --voice gof-latin-nano`.
