# Bemba nano voice (`bem-nano`)

A 164,577-parameter Bemba front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-bem`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 181,408 | `1e043942a57d03b4c34ee97b30ed9bd695675f2f96e3ee494f50489f4292fe38` |
| `meta.json` | 854 | `37291b3593e0ade44fe1d46e6c96adf301e22cefaf753f13784ebfe67f83982e` |
| `nano_q8_meta.h` | 6,405 | `83f061f1df48ea6fbca9d7b513eab3f888f52b9ea927f4dc599852d06ba1cf8d` |
| `vocab.json` | 787 | `43b01574fe78e6ae55714590e4f6e4aaddbde1f0cf1f6efcfa5d498e6a40af64` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-bem`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice bem-nano`).
