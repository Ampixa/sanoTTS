# Mongolian nano voice (`mn-nano`)

A 166,871-parameter Mongolian front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-mon`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 190,576 | `6fb35e70a7ee461ea3b5ed96c35a58d00ae372ad1500e4d54ec11251f9356680` |
| `meta.json` | 858 | `dff458a86adff513e2623c11f3178eba84666e3ffbac53c15ebb38341e8a2baa` |
| `nano_q8_meta.h` | 6,412 | `f8c02f90913570dc736bde07624a6881234ab01bf2be5ee57d11dabf5ab0ce86` |
| `vocab.json` | 1,218 | `f7a6efc5faf7d10b7c2d5aa4d0d4af3afeb7a75b8a0e7a09c20f792ebb3de39a` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-mon`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice mn-nano`).
