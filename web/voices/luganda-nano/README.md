# Luganda nano voice (`lg-nano`)

A 164,355-parameter Luganda front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-lug`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,512 | `cadc5f6e7ea6193a681a0f04a60782e799b605333f905efde1b85e7babcb6bc4` |
| `meta.json` | 856 | `045c5366163063c378d235e51ef61f8da8458d8421a5c3d53ff791b0de8dd293` |
| `nano_q8_meta.h` | 6,401 | `19c9f353ba52ec3230ab2a352b1d4de10aa3f481453eca11601d8b3eeb089dfb` |
| `vocab.json` | 741 | `25e8ea4885e59bc12aa4358c9a1d125ba846ecc5211566871a67c5e300d585d6` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-lug`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice lg-nano`).
