# Burmese nano voice (`my-nano`)

A 166,353-parameter Burmese front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-mya`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 188,512 | `b0505f80625c2ea32a9ca13913001c1ca1d6e5e073ea7b353e0980b65bc30336` |
| `meta.json` | 856 | `3905ccc9ec9b127725116c6b75ea0a75fac25aa091af0b818a3ef7064f8fb1cb` |
| `nano_q8_meta.h` | 6,409 | `5cb64c571a24b78fecda0eecc1832084da5b46c01c6e9ccdf3ad6eaddf19a06e` |
| `vocab.json` | 1,201 | `1d0d4f5c0b38a5305347faff41050853783947d2ebaf9702b672fa6c6cb38ab6` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-mya`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice my-nano`).
