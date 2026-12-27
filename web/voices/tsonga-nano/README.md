# Tsonga nano voice (`ts-nano`)

A 164,355-parameter Tsonga front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-tso`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `c20d85b95ea84c8c02de1dfd2a6216a414e65928322c035cbe350d305f150d49` |
| `meta.json` | 855 | `e6d726a6376ccab12d3ab981fa4f57740e005000dab4fd6e6232fa86b5582fa9` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 740 | `2a120ac4cac4905d36f8141ed4baefdb280b13a3d473a191928a33337a2467e6` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-tso`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice ts-nano`).
