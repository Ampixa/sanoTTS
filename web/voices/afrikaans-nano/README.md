# Afrikaans nano voice (`af-nano`)

A 110,143-parameter Afrikaans voice at 24 kHz. Piper 1.8 ids (`phoneme_type: espeak`, voice `af`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `161d0675de6a2766c42b64de018dc03fe4893dde93ccf9fa6be268eaad2115de` |
| `front_q8.bin` | 99,216 | `d86d3bb35e098a27ae9aca0ee5bd7de42b379162b77d7028077d8077029591d4` |
| `meta.json` | 794 | `a924ac4029913f84b566c03d2e10ca4913212b80b6116d7a9ff50348f24a4d63` |
| `nano_q8_meta.h` | 6,374 | `e83d5d1fa093ba5807a73000e30e113bb34dc4d68ab625fdb24a31eb5574c261` |
| `piper-phoneme-config.json` | 6,605 | `afa86761f3c6738bea27e20fa8174df0ce1f021b5a8d3504d9358880b1f53155` |

## License & Attribution

Source dataset (OpenSLR 32 / Google): CC-BY-SA-4.0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice af-nano`).
