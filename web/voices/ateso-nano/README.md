# Ateso nano voice (`teo-nano`)

A 164,133-parameter Ateso front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-teo`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,632 | `f0677530868acf82534f6da5d11f89d32aee23ed8f923f47af3b20d6e8f68a93` |
| `meta.json` | 854 | `7d31e5a23cfc640482c41df35ae9b7780c0996fa7d9eb2c1c33c1596050e61c7` |
| `nano_q8_meta.h` | 6,401 | `537a8399f8846ea8155f2c0f9f485efb7cf0d12e5e1587075c57b2228b1a5563` |
| `vocab.json` | 706 | `ac61bc0d2d09b44ce8d5e5136122b3aad9178e0baf9121d4d2aefbe9500f6e2f` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-teo`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice teo-nano`).
