# Sundanese nano voice (`su-nano`)

A 164,873-parameter Sundanese front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-sun`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,592 | `74d6c5e5f76248675205593cfb99bb00b0c243abc636160534d230fcf7c98950` |
| `meta.json` | 858 | `a43f073d38ba3afd37d6eba9fb516762998a7acecf09b712766602c3ed968d74` |
| `nano_q8_meta.h` | 6,405 | `7446fd4ddcbe392ba83f17495fe0512a8d1032d8e58353e3becedaa877a40b98` |
| `vocab.json` | 831 | `8e0a7d50394e369b1ebe71e81cd5d3897315e34746551dd0f55518342e35fdf8` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-sun`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice su-nano`).
