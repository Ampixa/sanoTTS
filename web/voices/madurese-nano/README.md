# Madurese nano voice (`mad-nano`)

A 164,651-parameter Madurese front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-mad`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,696 | `552cd71c1a5404be465c1cf8073b93d3ec5ce8bd2d10473026be2eeb6f49d16a` |
| `meta.json` | 857 | `7636df42a3d24bcd30c55816d8ca58e15a76685f1b3c5212c8908b2636ec289f` |
| `nano_q8_meta.h` | 6,405 | `2a1e17776e480cef528d7eab1cc30ddab894dcb2ab1df3b041b64a4fa4a328e7` |
| `vocab.json` | 797 | `45e407b8f85a3b2d737bdf2a7664ba8bf5bf2e5e5717a40152255272911a419d` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-mad`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice mad-nano`).
