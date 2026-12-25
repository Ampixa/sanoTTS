# Kannada nano voice (`kn-nano`)

A 110,143-parameter Kannada voice at 24 kHz. Piper 1.8 ids (`phoneme_type: espeak`, voice `kn`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `fd04928e354f1c97e50cb7866e646e41822eacfe15890520fee2c9fae840d90b` |
| `front_q8.bin` | 99,216 | `bf9539cca5a20253727de6d0babe58e58f74648306b579f08f4c12e8ba40798e` |
| `meta.json` | 792 | `090323d949354e4f2684b1377bb752794ecf7690e2604f43fb1cecbcc761aa84` |
| `nano_q8_meta.h` | 6,374 | `e83d5d1fa093ba5807a73000e30e113bb34dc4d68ab625fdb24a31eb5574c261` |
| `piper-phoneme-config.json` | 7,148 | `f9f94a32811703e658f19fa0d7cfa3a11301be6d145922fcecc0427b38bfc7b4` |

## License & Attribution

Source dataset (OpenSLR 79 / Google Indic): CC-BY-SA-4.0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice kn-nano`).
