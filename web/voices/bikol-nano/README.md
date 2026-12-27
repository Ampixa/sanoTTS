# Central Bikol nano voice (`bcl-nano`)

A 164,429-parameter Central Bikol front end at 24 kHz using zero-eSpeak character tokenization (`phoneme_type: mms`, teacher `facebook/mms-tts-bcl`) and the shared `universal-mms-s128` harmonic-plus-noise DSP vocoder (382,738 params, 761 KB cached once across all MMS languages).

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `front_q8.bin` | 180,816 | `15598cc38aec17a00e12cdbf05fb0064dff59499ee96d9ca5794266c473fe6bf` |
| `meta.json` | 854 | `208d77b8fc832b1dfea3391e83683f9bd90d003b0bff7060653d682ef7adce53` |
| `nano_q8_meta.h` | 6,404 | `fb534e58df766277870e45c51aec76ff14c14e43db3755a27215f19d6f80e947` |
| `vocab.json` | 755 | `9870daf70d2129779d77bb9c81fb05e16931c1d8722e5ce0c22a020c41c5918a` |

## License & Attribution

Distilled from Meta MMS (`facebook/mms-tts-bcl`): **CC-BY-NC-4.0 (non-commercial)**.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install sanotts` (`sanotts say "..." --voice bcl-nano`).
