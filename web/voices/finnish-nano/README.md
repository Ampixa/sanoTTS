# Finnish nano voice (`fi-nano`)

A 110,143-parameter Finnish voice at 24 kHz. Piper 1.8 ids (`phoneme_type: espeak`, voice `fi`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `f325fcba3a428529e101803a77be5465d5b5cac1a83328d778532e3338e80e6e` |
| `front_q8.bin` | 99,216 | `610f828ae3dc7628427a7dff4d1b135cd640df4309473fc14f467ea162fe6acd` |
| `meta.json` | 792 | `de761b12e06d11dd1aa1062f7e97e39b57801f2a5d4669ef3347639d0a9ee339` |
| `nano_q8_meta.h` | 6,374 | `fe0ccbeff6b90e198c9a5a0f801752cabd348d4818367a016732273bf90e9801` |
| `piper-phoneme-config.json` | 6,079 | `716ad6fd8cadcdf2f926e76d6f5ce757a93a3fe55e78077319006ea27e60777f` |

## License & Attribution

Source dataset (Finnish Single Speaker / Harri): CC0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice fi-nano`).
