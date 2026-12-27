# Kikuyu nano voice (`ki-nano`)

A 164,873-parameter Kikuyu front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-kik`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,592 | `d521459f7d280ce4ac2ee03afdcd27803880a0aff1e9ed11aa509e0ea0c35f20` |
| `meta.json` | 855 | `d22f075af176d9d8fe94b93a095a3cf681a893b1f05d5cb89bdb757c8ca7964e` |
| `nano_q8_meta.h` | 6,405 | `7446fd4ddcbe392ba83f17495fe0512a8d1032d8e58353e3becedaa877a40b98` |
| `vocab.json` | 834 | `f15e18d081cdf220f5913b741d7f8896b2bca9be023474232dd6dd22a1ab92c3` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-kik`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice ki-nano`).
