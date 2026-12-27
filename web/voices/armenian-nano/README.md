# Armenian nano voice (`hy-nano`)

A 109,630-parameter Armenian studio voice at 24 kHz. Piper 1.9 ids (`phoneme_type: espeak`, voice `hy`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `135f7c2fd1002bcdcc48296c0c53e8c1e41d53457635506bdc9fcdd010ff4293` |
| `front_q8.bin` | 97,168 | `894ffa85181d0777003661e7ba2cfc03ab353e20f0ace032a5e1515a7d26854b` |
| `meta.json` | 793 | `1e0f766579943d6148daf3a25e02b7f88df1e546827f141bbd43dc1408cfda2f` |
| `nano_q8_meta.h` | 6,374 | `84e8127ee45f248b5b2b085ad0522950e5aab8f17d6233e1057cb4a26c767219` |
| `piper-phoneme-config.json` | 4,967 | `01a8458d4ff226fac1b7dc7b1f619851fdbc8a9bd09d6a604e65e304c9600c2e` |

## License & Attribution

Source dataset (Piper Armenian / Gor): GPL-2.0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice hy-nano`).
