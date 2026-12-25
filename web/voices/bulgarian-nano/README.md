# Bulgarian nano voice (`bg-nano`)

A 110,143-parameter Bulgarian voice at 24 kHz. Piper 1.8 ids (`phoneme_type: espeak`, voice `bg`), int8 local-feature front end, and harmonic-plus-noise DSP decoder.

## Files

| File | Bytes | SHA-256 |
|---|---:|---|
| `dsp_decoder.npz` | 104,164 | `90bd77d4b53dcdf4e740aa4f7f72b900c755dabb3eb2d82a87dc24f2e0ee8b33` |
| `front_q8.bin` | 99,216 | `2da7b1a331801c4bccf05c73e407dc4304d28bb7d50bf136e4937cbc644fb140` |
| `meta.json` | 794 | `f2cbf4af059d825f76b2d05c05dc7c4da70796d6f82ab4476ce2b53aea162dbc` |
| `nano_q8_meta.h` | 6,374 | `e83d5d1fa093ba5807a73000e30e113bb34dc4d68ab625fdb24a31eb5574c261` |
| `piper-phoneme-config.json` | 6,107 | `5e604812cfc68864643ae2b76bdfaea24142afb21f1830f099f2362a3280d514` |

## License & Attribution

Source dataset (OHF-Voice Dimitar / Piper): CC0.

## Commercial use

For commercial use or licensing inquiries, please contact Ampixa Labs (ashish@ampixa.com / https://ampixa.com).

## Use

Use with `pip install "sanotts[piper]"` (`sanotts say "..." --voice bg-nano`).
