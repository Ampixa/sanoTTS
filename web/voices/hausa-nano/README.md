# Hausa nano voice (`ha-nano`)

A 164,651-parameter Hausa front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-hau`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,696 | `977ff752698186d0fc1fc36edb465f9c846564cdc6db4299e6aeef5a8041fed7` |
| `meta.json` | 854 | `c02ec3a9e4d63f6ec829b6df010b66447592682fa4bba16f768d0c1d53b49581` |
| `nano_q8_meta.h` | 6,405 | `2a1e17776e480cef528d7eab1cc30ddab894dcb2ab1df3b041b64a4fa4a328e7` |
| `vocab.json` | 799 | `5e8aee406f9c6c36d750a464e1f6adc4fc79c27aa38d2ddcba38c22fb0603ed3` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-hau`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice ha-nano`).
