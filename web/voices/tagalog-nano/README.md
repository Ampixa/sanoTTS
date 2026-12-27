# Tagalog nano voice (`tl-nano`)

A 165,317-parameter Tagalog front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-tgl`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 184,368 | `6ab6b990b58f96afe78778acdbb5f5e7681368529806a2a29e8fa7baf608ed48` |
| `meta.json` | 856 | `f0e83cf2ac536ab14f6f7156cca3ef48fa866ff7a7ebd8a09fec5add2be01b8c` |
| `nano_q8_meta.h` | 6,409 | `6c4c414d35d7dab78a0c6d8dca53a302420bddfe0f2380b48cb3d9382cc4fe7e` |
| `vocab.json` | 913 | `cb036e9c5a1d911a72985139edd16871e2a881dc828ac95e288bdc8632eaae45` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-tgl`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice tl-nano`).
