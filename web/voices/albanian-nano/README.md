# Albanian nano voice (`sq-nano`)

A 110,143-parameter Albanian voice at 24 kHz. Piper 1.8 ids (`phoneme_type: espeak`, voice `sq`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `0aec25950a69d95b71ad5a91e9fe23f101fdfa4d205b8eb74d39689c111d4300` |
| `front_q8.bin` | 99,216 | `9baeeedbe48c6f259853a7580236cec6170fc7cdb384bd953a84be3b0668368c` |
| `meta.json` | 793 | `fd38dfca94d62fcc46557c48aa8c148149c44939925040dd3c4d3075fe57816e` |
| `nano_q8_meta.h` | 6,374 | `e83d5d1fa093ba5807a73000e30e113bb34dc4d68ab625fdb24a31eb5574c261` |
| `piper-phoneme-config.json` | 6,208 | `16aebd81e968327c28410916437e69939d7c3000bf3945717619e1a4d943d839` |

## License & Attribution

Source dataset (folsh.ai Edon / Piper): CC0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice sq-nano`).
