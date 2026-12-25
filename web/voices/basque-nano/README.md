# Basque nano voice (`eu-nano`)

A 110,143-parameter Basque voice at 24 kHz. Piper 1.8 ids (`phoneme_type: espeak`, voice `eu`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `c204a4190cd17ff693dc1b163c1d9765e255a1ba4fa8c8fa2427396b22f2f689` |
| `front_q8.bin` | 99,216 | `d31ba156326cc63e06fcedf457b0c0232e04b8a7d8d2869ebaf65b46d641754b` |
| `meta.json` | 791 | `ded854ea4b7d5b27d445779507f6e1212ddb6204d53e7b846d5cc7bdc6cb0a01` |
| `nano_q8_meta.h` | 6,374 | `e83d5d1fa093ba5807a73000e30e113bb34dc4d68ab625fdb24a31eb5574c261` |
| `piper-phoneme-config.json` | 6,227 | `a2acbda86fa93b70e695a92f8aa2f987a48ab52db04337758c4a3bab63c4dba2` |

## License & Attribution

Source dataset (Antton Dataset): CC-BY-4.0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice eu-nano`).
