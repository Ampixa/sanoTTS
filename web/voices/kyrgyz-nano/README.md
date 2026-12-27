# Kyrgyz nano voice (`ky-nano`)

A 164,947-parameter Kyrgyz front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-kir`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 182,880 | `72553d28ce92784eeb00cdd80aa05ba6e0de52e82e19d78d668e783cabc50f76` |
| `meta.json` | 855 | `299aa2c4f68114caed25b4058efd4ae2758e4dd2d9a1ff5013bf879bf2c661a0` |
| `nano_q8_meta.h` | 6,407 | `be3499ca55dd556f1a8df7c77246cb945bd41dfe4e86292ae206ed570d948772` |
| `vocab.json` | 880 | `4c4b2165999ce4ec8430188b63c59cb30ebecf1d77da34c83b8650e21936b71c` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-kir`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice ky-nano`).
