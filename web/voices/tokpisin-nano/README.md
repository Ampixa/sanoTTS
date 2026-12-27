# Tok Pisin nano voice (`tpi-nano`)

A 164,873-parameter Tok Pisin front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-tpi`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,592 | `0ef83c5affd363be2bbf57cdc41ea7be46af136a022304cdb9f0d80348114cb0` |
| `meta.json` | 857 | `3e9712cbc6ee4751872aed88b23b660fcbb5d2c5e8502a66e0357be55af8f082` |
| `nano_q8_meta.h` | 6,405 | `7446fd4ddcbe392ba83f17495fe0512a8d1032d8e58353e3becedaa877a40b98` |
| `vocab.json` | 831 | `2eef585cd0cd83527a9ea5cb58edc1484e5d76affc9176f0abf0bd12c032359a` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-tpi`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice tpi-nano`).
