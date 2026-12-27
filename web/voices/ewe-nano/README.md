# Ewe nano voice (`ee-nano`)

A 165,909-parameter Ewe front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-ewe`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 186,736 | `b2b9a35ede2933bc964c94ac7965b5e7cd03bf8cffc2facecf29766874acff37` |
| `meta.json` | 852 | `cecb68d87959f074636f336dc1c6b398263bfef308d22379e0b2b42b5691b53a` |
| `nano_q8_meta.h` | 6,409 | `925086db4f0d790bf4518edf1ed6b59e8a86acb370eeb848a6da258bdadde7d0` |
| `vocab.json` | 1,038 | `f0bfb889698bf36afdeaeb16f0269bc55445cf0352b0de17b9a304a2f79b1335` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-ewe`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice ee-nano`).
