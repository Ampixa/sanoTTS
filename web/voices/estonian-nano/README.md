# Estonian nano voice (`et-nano`)

A 110,143-parameter Estonian voice at 24 kHz. Piper 1.8 ids (`phoneme_type: espeak`, voice `et`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `fbd41017688391ea9379f89e22cffcf17e9a8f43c3eca81182bee4390317b5c0` |
| `front_q8.bin` | 99,216 | `4c3e525c438c52fc9f4ea49d73a0d7553679f7681b894c62895c012c9a1cf124` |
| `meta.json` | 793 | `6287335ff91782cbefc06a408f12d47a6ba26182e6e0c1ecf5bba982f7dde7c6` |
| `nano_q8_meta.h` | 6,374 | `e83d5d1fa093ba5807a73000e30e113bb34dc4d68ab625fdb24a31eb5574c261` |
| `piper-phoneme-config.json` | 6,353 | `281235a43df750a5ca3edc0c752a74c3487e63609c53468a7fce1d4b93d161af` |

## License & Attribution

Source dataset (UT Estonian News Speech Corpus): CC-BY.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice et-nano`).
