# Norwegian nano voice (`no-nano`)

A 110,143-parameter Norwegian voice at 24 kHz. Piper 1.8 ids (`phoneme_type: espeak`, voice `nb`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `88a54be3acf999153745af1c08ecd54cebe6dff45f00d5f74af28904048308f3` |
| `front_q8.bin` | 99,216 | `1b15dc7d352edee52a92c5377c3b5046830977089b96c40874fa8b9ac9540e65` |
| `meta.json` | 794 | `98e71cc4a1bb2435931e23335bc8d6d1a0dc3a1a6d2f78bdf5d268d0e697775d` |
| `nano_q8_meta.h` | 6,374 | `e83d5d1fa093ba5807a73000e30e113bb34dc4d68ab625fdb24a31eb5574c261` |
| `piper-phoneme-config.json` | 6,256 | `373bcab7364e99f8ab9d4ffc79dfb7599171000e62c010d4354a3268bd2d404c` |

## License & Attribution

Source dataset (Språkbanken Talesyntese): CC0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice no-nano`).
