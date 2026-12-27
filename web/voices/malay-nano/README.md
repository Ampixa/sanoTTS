# Malay nano voice (`ms-nano`)

A 164,651-parameter Malay front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-zlm`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,696 | `ae1dd20c074f8ef6d3900eea29f185279b0f2bd388361f5e0853c14c1fbcf35b` |
| `meta.json` | 854 | `6e18d9c25a72d1c1ca276dd2aac5552e0495eb99a79c99acdf63abcdb7865a21` |
| `nano_q8_meta.h` | 6,405 | `2a1e17776e480cef528d7eab1cc30ddab894dcb2ab1df3b041b64a4fa4a328e7` |
| `vocab.json` | 794 | `42795552f2e13891206980c7ddb46f8c83870018ee46bbd695c6adcb41e3bf22` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-zlm`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice ms-nano`).
