# Kinyarwanda nano voice (`rw-nano`)

A 165,391-parameter Kinyarwanda front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-kin`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,656 | `f80dcf6fb86f3af4cbd12e63ee8ec4c739bf546e9202f36414f75e1ec21cd521` |
| `meta.json` | 860 | `54496b6527da4425c499a580853460387bf5fc95ba8a15b50202dfedbd5681d9` |
| `nano_q8_meta.h` | 6,409 | `14c42e41bee852c0ddea03c0cc2c4c14cfb0c1349ed4717f013e741344ae9c64` |
| `vocab.json` | 927 | `424cd2d780806caf849551544b1cc87ffe7b9c589dee010c5a05a655b0650f96` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-kin`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice rw-nano`).
