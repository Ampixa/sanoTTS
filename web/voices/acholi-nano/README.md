# Acholi nano voice (`ach-nano`)

A 164,207-parameter Acholi front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-ach`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 179,920 | `af19a8b63950999608466755da22d7fc38820cef806d1a72b78cb200f802c3ae` |
| `meta.json` | 855 | `bad2d9f08af6c0709a7396ac467ffd1086d85fc9312187ceee322babc6d227d7` |
| `nano_q8_meta.h` | 6,401 | `ea752ff2e84877289aa461733dc0e33ec9771814cfabee407ebc87ad43d4658e` |
| `vocab.json` | 715 | `4668391d39c5644cfe937a5bd3def4c975ea56d688752c5d4786dbc03270204a` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-ach`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice ach-nano`).
