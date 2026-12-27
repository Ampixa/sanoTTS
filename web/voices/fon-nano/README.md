# Fon nano voice (`fon-nano`)

A 165,539-parameter Fon front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-fon`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 185,248 | `acf059e9fdec6f0fd3e386c85770914b5cdcfc071bf46f2830c230e61d2b0392` |
| `meta.json` | 852 | `82b3b6740856cc311b1b3a9c139bada088652c0b8a6636652c566429a291e83c` |
| `nano_q8_meta.h` | 6,409 | `d701dba32fbb1262204208a0459c8cb2b82a343129d8772755a6a11765b357c7` |
| `vocab.json` | 966 | `112d5ee80932916a5133dc393cc6a4c7f2d2e8cf96d9ce0eb91dad27cf52a87a` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-fon`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice fon-nano`).
